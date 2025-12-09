// Compute triangular factors of an SPD matrix using GPU
// - given an SPD matrix A, compute upper triangular matrix R such that 
//   A = R'*R, where R' is the transpose of R
//
// SPD = Symmetric Positive Definite, doesn't require pivoting during factorization
//
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <new>
#include <chrono>
#include <iostream>

#define MAX_MATRIX_SIZE 4096
#define TOL 1.0e-8

#define ERR_MALLOC 1
#define ERR_MEMCPY 2
#define ERR_KERNEL 3

#define DEBUG 1

// Define Matrix

typedef struct {
        int  n;             // order of matrix (number of rows and columns)
        double **elements;      // Allows access to array values as a matrix
        double *array;			// Linear array, stores matrix row-by-row
} Matrix;

// Device routines ..............................................................

__global__ void device_create_matrix_on_device(Matrix); 

/* 
Block-and-grid parallel Cholesky building blocks.

Kernels:
  - kernel_compute_sqrt_pivot: single-thread computes sqrt(A[k][k]) and stores it to d_pivot.
  - kernel_normalize_row: 1D grid of blocks divides the k-th row A[k][j] by sqrt_pivot for j = k..n-1.
  - kernel_update_trailing: 2D grid of blocks updates the trailing submatrix for i>k, j>k:
        A[i][j] -= A[k][j] * A[k][i]
    Each thread maps to one (i,j) position (stride-safe).
  - kernel_zero_subdiag: 1D grid zeroes A[j][k] for j = k+1..n-1.

These kernels are launched from the host in a loop over k (pivot index). Launching
the normalize and update kernels with >1 blocks allows the work for each pivot
to be distributed across multiple multiprocessors. The algorithm preserves the
original scalar update semantics but parallelizes the expensive per-pivot work.
*/
__global__ void kernel_compute_sqrt_pivot(Matrix A, int k, double *d_pivot) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        double pivot = A.elements[k][k];
        double sv = sqrt(pivot);
        *d_pivot = sv;
    }
}

__global__ void kernel_normalize_row(Matrix A, int k, double *d_pivot) {
    int n = A.n;
    double sv = *d_pivot;
    // global thread index
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int j = k + gid; j < n; j += stride) {
        if (j >= k) {
            A.elements[k][j] = A.elements[k][j] / sv;
        }
    }
}

__global__ void kernel_update_trailing(Matrix A, int k) {
    int n = A.n;
    int ix = blockIdx.x * blockDim.x + threadIdx.x; // row offset index (i-k-1)
    int iy = blockIdx.y * blockDim.y + threadIdx.y; // col offset index (j-k-1)
    int i = k + 1 + ix;
    int j = k + 1 + iy;
    if (i < n && j < n) {
        // Perform the scalar update for A[i][j]
        double a_ki = A.elements[k][i];
        double a_kj = A.elements[k][j];
        A.elements[i][j] -= a_kj * a_ki;
    }
}

__global__ void kernel_zero_subdiag(Matrix A, int k) {
    int n = A.n;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int j = k + 1 + gid; j < n; j += stride) {
        A.elements[j][k] = 0.0;
    }
}

__global__ void device_create_matrix_on_device(Matrix A) {

    for (int i = 0; i < A.n; i++) A.elements[i] = &(A.array[i*A.n]);
}

// Host routines ..............................................................

Matrix cholesky_factorization(Matrix&);
Matrix product_with_transpose(Matrix& R);
int compare_matrix(Matrix&, Matrix&);
Matrix clone_matrix(Matrix& A); 
void initialize_spd_matrix(Matrix&, double);
Matrix create_matrix(int, int); 
void free_matrix_memory(Matrix&);
void print_matrix(Matrix&); 
void check_error(cudaError_t, int); 
void print_device_properties(); 

// Cholesky factorization on the host (provided for reference only)
// - return R where R is an upper triangular matrix
//   such that A = R'*R (R' = transpose of R)
// 
Matrix cholesky_factorization(Matrix& A) {
    double sqrt_pivot;
    Matrix R = clone_matrix(A);
    for (int k = 0; k < R.n; k++) {
        sqrt_pivot = sqrt(R.elements[k][k]);
        for (int j = k; j < R.n; j++) {
            R.elements[k][j] = R.elements[k][j]/sqrt_pivot;
        }
        for (int i = k+1; i < R.n; i++) {
            for (int j = k+1; j < R.n; j++) {
                R.elements[i][j] -= R.elements[k][j] * R.elements[k][i];
            }
        }
        for (int j = k+1; j < R.n; j++) {
            R.elements[j][k] = 0.0;
        }
    }
    return R;
}

// Product with transpose
// - return C = R' * R
Matrix product_with_transpose(Matrix& R) {
    Matrix C = create_matrix(R.n,R.n); 
    for (int i = 0; i < R.n; i++) {
        for (int j = 0; j < R.n; j++) {
            C.elements[i][j] = 0.0;
            for (int k = 0; k < R.n; k++)
                C.elements[i][j] += R.elements[k][i]*R.elements[k][j];
        }
    }
    return C;
}

// Compare if matrix is identical to another by checking if 
// their elements are identical within specified tolerance
int compare_matrix(Matrix& A, Matrix& B) {
    int error = 0;
    if (A.n != B.n) return error;
    if (A.n != B.n) return error;  
    for (int i = 0; i < A.n; i++) {
        for (int j = 0; j < A.n; j++) {
            if (fabs(A.elements[i][j] - B.elements[i][j]) > TOL) error = 1;
        }
    }
    return error;
}   

// Clone matrix 
Matrix clone_matrix(Matrix& A) {
    Matrix C = create_matrix(A.n, A.n);
    for (int i = 0; i < C.n; i++) {
        for (int j = 0; j < C.n; j++) {
            C.elements[i][j] = A.elements[i][j];
        }
    }
    return C;
}

// Initialize an SPD matrix (for testing factorization routine)
void initialize_spd_matrix(Matrix& A, double delta) {
    double value;
    for (int i = 0; i < A.n; i++) {
        A.elements[i][i] = delta;
    }
    for (int i = 0; i < A.n; i++) {
        for (int j = i+1; j < A.n; j++) {
            value =(double)(rand())/(double)(RAND_MAX);
            A.elements[i][j] = value;
            A.elements[j][i] = value;
            A.elements[i][i] += fabs(A.elements[i][j]);
            A.elements[j][j] += fabs(A.elements[i][j]);
        }
    }
}

// Create new matrix
// - matrix entries are uninitialized
Matrix create_matrix(int num_rows, int num_cols) {
    Matrix A;
    A.n = num_rows;
    A.n = num_cols;
    A.elements = new double *[A.n];
    A.array = new double[A.n*A.n];
    for (int i = 0; i < A.n; i++) A.elements[i] = &(A.array[i*A.n]);
    return A;
}

// Delete matrix arrays 
void free_matrix_memory(Matrix& A) {
    delete A.elements;
    delete A.array;
}

// Print matrix
void print_matrix(Matrix& A) {
    printf("\n... Printing matrix ... \n");
    for (int i = 0; i < A.n; i++) {
        for (int j = 0; j < A.n; j++) {
            printf(" %8.4f", A.elements[i][j]);
        }
        printf("\n");
    }
}

// Generic error
void check_error(cudaError_t err, int type) {
	if (err != cudaSuccess) {
	    switch(type) {
		    case ERR_MALLOC: 
				fprintf(stderr, "Failed cudaMalloc (error code %s)!\n", cudaGetErrorString(err));
				break;
		    case ERR_MEMCPY: 
				fprintf(stderr, "Failed cudaMemcpy (error code %s)!\n", cudaGetErrorString(err));
				break;
		    case ERR_KERNEL: 
				fprintf(stderr, "Failed kernel launch (error code %s)!\n", cudaGetErrorString(err));
				break;
		}
        exit(0);
	}
}

// Print device properties
void print_device_properties() {
    int i, deviceCount;
    cudaDeviceProp deviceProp;
    cudaGetDeviceCount(&deviceCount);
    printf("------------------------------------------------------------\n");
    printf("Number of GPU devices found = %d\n", deviceCount);
    for ( i = 0; i < deviceCount; ++i ) {
        cudaGetDeviceProperties(&deviceProp, i);
        printf("[Device: %1d] Compute Capability %d.%d.\n", i, deviceProp.major, deviceProp.minor);
        printf(" ... multiprocessor count  = %d\n", deviceProp.multiProcessorCount);
        printf(" ... max threads per multiprocessor = %d\n", deviceProp.maxThreadsPerMultiProcessor);
        printf(" ... max threads per block = %d\n", deviceProp.maxThreadsPerBlock);
        printf(" ... max block dimension   = %d, %d, %d (along x, y, z)\n",
                deviceProp.maxThreadsDim[0], deviceProp.maxThreadsDim[1], deviceProp.maxThreadsDim[2]);
        printf(" ... max grid size         = %d, %d, %d (along x, y, z)\n",
                deviceProp.maxGridSize[0], deviceProp.maxGridSize[1], deviceProp.maxGridSize[2]);
        printf(" ... warp size             = %d\n", deviceProp.warpSize);
        printf(" ... clock rate            = %d MHz\n", deviceProp.clockRate/1000);
    }
    printf("------------------------------------------------------------\n");
}

// Main Program ................................................................

int main(int argc, char *argv[]) {

	cudaError_t err = cudaSuccess;

    // Timing variables
    cudaEvent_t start, stop;            // GPU timing variables
    float time_array[5];

    // Print device properties
    //print_device_properties();

    // Get device information and set device to use
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount > 0) {
        cudaSetDevice(0);
    } else {
        printf("Warning: No GPU device found ... results may be incorrect\n");
    }

    // Timing initializations
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Read input, validate
    // if (argc != 2) {
    //     printf("Need one integer as input \n");
    //     printf("Use: <executable_name> <matrix_size>\n");
    //     exit(0);
    // }
    // int matrix_size = atoi(argv[argc-1]);
    // if (matrix_size > MAX_MATRIX_SIZE) {
    //     printf("Maximum matrix size allowed: %d.\n", MAX_MATRIX_SIZE);
    //     exit(0);
    // };

    if (argc < 3 || argc > 4) {
    printf("Usage: %s <matrix_size> [threads_per_block] [tile_block_size]\n", argv[0]);
    printf("Example: %s 2048 256 8\n", argv[0]);
    exit(0);
    }

    int matrix_size = atoi(argv[1]);
    if (matrix_size > MAX_MATRIX_SIZE) {
        printf("Maximum matrix size allowed: %d\n", MAX_MATRIX_SIZE);
        exit(0);
    }

    // Default block size = 256 if not passed
    int threads1D = 256;
    if (argc == 3) {
        threads1D = atoi(argv[2]);
        if (threads1D <= 0 || threads1D > 1024) {  // safety check
            printf("Invalid threads_per_block (1-1024 allowed)\n");
            exit(0);
        }
    }

    int blockSize = 16;
    if (argc == 4) {
        blockSize = atoi(argv[3]);
        if (blockSize < 1 || blockSize > 32) {  // safety check
            printf("Invalid blockSize (1-32 allowed)\n");
            exit(0);
        }
    }

    // Initialize matrix A
    Matrix A = create_matrix(matrix_size, matrix_size); 
    initialize_spd_matrix(A, 1.0);

   
    Matrix MatrixCPUOut = cholesky_factorization(A); 

    auto start_c = std::chrono::high_resolution_clock::now();
    MatrixCPUOut = cholesky_factorization(A); 
    auto stop_c = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = stop_c - start_c;
    std::cout << "CPU execution time: " << elapsed.count() << " seconds" << std::endl;

    // Create a copy of A on the device
    // - initialize number of rows and columns of the copy
    // - allocate dA.elements and dA.array on device
    // - copy A.array that has matrix entries to the device
    // - initialize dA.elements on the device 
    Matrix dA;
    dA.n = A.n;
    dA.n = A.n;
	
    // Allocate linear arrays on device
    size_t size_elements = dA.n*sizeof(double *);
    size_t size_array = dA.n*dA.n*sizeof(double);
    err = cudaMalloc(&dA.elements, size_elements); check_error(err, ERR_MALLOC); 
    err = cudaMalloc(&dA.array, size_array); check_error(err, ERR_MALLOC);

    // Copy matrix elements to device
    err = cudaMemcpy(dA.array, A.array, size_array, cudaMemcpyHostToDevice); check_error(err, ERR_MEMCPY);

    // Initialize row pointer array dA.elements on device
    device_create_matrix_on_device<<<1,1>>>(dA); 
    err = cudaGetLastError(); check_error(err, ERR_KERNEL);

    // Allocate device memory to hold pivot scalar for each iteration
    double *d_pivot;
    err = cudaMalloc(&d_pivot, sizeof(double)); check_error(err, ERR_MALLOC);

    // Compute Cholesky factor on device (blocked per-pivot launches)
    cudaEventRecord( start, 0 );

    int n = dA.n;

    // Choose reasonable launch parameters
    dim3 block2D(blockSize, blockSize);
    
    for (int k = 0; k < n; k++) {
        // 1) compute sqrt pivot
        kernel_compute_sqrt_pivot<<<1,1>>>(dA, k, d_pivot);
        err = cudaGetLastError(); check_error(err, ERR_KERNEL);

        // 2) normalize row k across many blocks (so work is distributed across MPs)
        int cols = n - k;
        int grid_norm = (cols + threads1D - 1) / threads1D;
        if (grid_norm < 1) grid_norm = 1;
        kernel_normalize_row<<<grid_norm, threads1D>>>(dA, k, d_pivot);
        err = cudaGetLastError(); check_error(err, ERR_KERNEL);

        // 3) update trailing submatrix using 2D grid (multiple blocks)
        int rows_tr = n - (k + 1);
        int cols_tr = n - (k + 1);
        if (rows_tr > 0 && cols_tr > 0) {
            int gridx = (rows_tr + block2D.x - 1) / block2D.x;
            int gridy = (cols_tr + block2D.y - 1) / block2D.y;
            dim3 grid2D(gridx, gridy);
            kernel_update_trailing<<<grid2D, block2D>>>(dA, k);
            err = cudaGetLastError(); check_error(err, ERR_KERNEL);
        }

        // 4) zero sub-diagonal entries in column k
        if (n - (k + 1) > 0) {
            int rows = n - (k + 1);
            int grid_zero = (rows + threads1D - 1) / threads1D;
            kernel_zero_subdiag<<<grid_zero, threads1D>>>(dA, k);
            err = cudaGetLastError(); check_error(err, ERR_KERNEL);
        }
    }

    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&(time_array[0]), start, stop);

    // Copy result matrix from device to host
    Matrix R = create_matrix(dA.n, dA.n);
    size_array = R.n*R.n*sizeof(double);

    err = cudaMemcpy(R.array, dA.array, size_array, cudaMemcpyDeviceToHost); check_error(err, ERR_MEMCPY);

    // Compute C = R'*R
    Matrix RtR = product_with_transpose(R);

    // Compare A with C = R'*R
    int error = compare_matrix(A,RtR);

    if (error != 0) {
        printf("+++  Houston, we have a problem!\n");
    } else {
        printf("+++  Matrix successfully factored\n"); 
	printf("Matrix size: %d, GPU execution time: %8.4f ms\n", A.n, time_array[0]); 
    }

    // Free allocated arrays for A, R, RtR on host
    free_matrix_memory(A); 
    free_matrix_memory(R); 
    free_matrix_memory(RtR); 
    free_matrix_memory(MatrixCPUOut);

    // Free allocated arrays for dA on device
    cudaFree(dA.elements);
    cudaFree(dA.array);
    cudaFree(d_pivot);
}
