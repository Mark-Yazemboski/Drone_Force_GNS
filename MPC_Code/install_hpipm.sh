#!/bin/bash
#Builds HPIPM (the QP solver inside acados) and BLASFEO (its linear algebra) and installs HPIPM's Python interface
#into the active conda environment. Run once, on a login node, with the environment activated:
#   conda activate gnn
#   bash install_hpipm.sh
#Then add the printed export line to ~/.bashrc (or the job script), so Python can find the libraries.
set -e

PREFIX=${1:-$HOME/hpipm_install}
mkdir -p "$PREFIX/src" && cd "$PREFIX/src"

git clone --depth 1 https://github.com/giaf/blasfeo.git
git clone --depth 1 https://github.com/giaf/hpipm.git

#X64_INTEL_HASWELL needs AVX2 (any recent Intel or AMD CPU); use TARGET=GENERIC if a node doesn't have it
cd blasfeo
make shared_library -j4 TARGET=X64_INTEL_HASWELL
make install_shared PREFIX="$PREFIX"
cd ..

cd hpipm
make shared_library -j4 BLASFEO_PATH="$PREFIX/blasfeo" TARGET=AVX
make install_shared PREFIX="$PREFIX"
pip install ./interfaces/python/hpipm_python
cd ..

echo
echo "Add this to ~/.bashrc (and to job scripts that don't load it):"
echo "export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:$PREFIX/hpipm/lib:$PREFIX/blasfeo/lib"
