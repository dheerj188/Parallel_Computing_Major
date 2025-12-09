#!/bin/bash
##ENVIRONMENT SETTINGS; CHANGE WITH CAUTION
#SBATCH --export=NONE                #Do not propagate environment
#SBATCH --get-user-env=L             #Replicate login environment
#
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=GPUImplementation      #Set the job name to "JobExample2"
#SBATCH --partition=gpu
#SBATCH --time=1-12:30:00               #Set the wall clock limit to 6hr and 30min
#SBATCH --nodes=1                    #Request 1 node
#SBATCH --exclusive
#SBATCH --ntasks-per-node=48          #Request 8 tasks/cores per node
#SBATCH --gres=gpu:1
#SBATCH --mem=360G                     #Request 360GB per node 
#SBATCH --output=serial_output.%j      #Send stdout/err to "output.[jobID]" 
#
##OPTIONAL JOB SPECIFICATIONS
##SBATCH --mail-type=ALL              #Send email on all job events
##SBATCH --mail-user=email_address    #Send all emails to email_address 
#
##First Executable Line
#
module load intel         # load Intel software stack 
#
module load CUDA/12.1
module load GCC/12.2.0


echo "====================== Running Charactertics =================================="

echo "====================== Running With varying thread sizes ======================"

echo "====================== Running with 256*256 ==================================="

./parallel_m.exe 256 512 1
echo 
./parallel_m.exe 256 512 2
echo
./parallel_m.exe 256 512 4
echo 
./parallel_m.exe 256 512 8
echo 
./parallel_m.exe 256 512 16
echo 
./parallel_m.exe 256 512 32
echo 

echo "====================== Running with 512*512 ==================================="

./parallel_m.exe 512 512 1
echo 
./parallel_m.exe 512 512 2
echo
./parallel_m.exe 512 512 4
echo 
./parallel_m.exe 512 512 8
echo 
./parallel_m.exe 512 512 16
echo 
./parallel_m.exe 512 512 32
echo 

echo "====================== Running with 1024*1024 ==================================="

./parallel_m.exe 1024 512 1
echo 
./parallel_m.exe 1024 512 2
echo
./parallel_m.exe 1024 512 4
echo 
./parallel_m.exe 1024 512 8
echo 
./parallel_m.exe 1024 512 16
echo 
./parallel_m.exe 1024 512 32
echo 

echo "====================== Running with 2048*2048 ==================================="

./parallel_m.exe 2048 512 1
echo 
./parallel_m.exe 2048 512 2
echo
./parallel_m.exe 2048 512 4
echo 
./parallel_m.exe 2048 512 8
echo 
./parallel_m.exe 2048 512 16
echo 
./parallel_m.exe 2048 512 32
echo 

echo "====================== Running with 4096*4096 ==================================="

./parallel_m.exe 4096 512 1
echo 
./parallel_m.exe 4096 512 2
echo
./parallel_m.exe 4096 512 4
echo 
./parallel_m.exe 4096 512 8
echo 
./parallel_m.exe 4096 512 16
echo 
./parallel_m.exe 4096 512 32
echo 

echo "============Running serial GPU implementation with varying matrix sizes============"

./serial.exe 256
./serial.exe 512
./serial.exe 1024
./serial.exe 2048
./serial.exe 4096

