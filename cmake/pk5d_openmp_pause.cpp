// Linked against the OpenMP runtime the modules use (cmake/Pk5dOpenMP.cmake): whether it has
// omp_pause_resource_all (OpenMP 5.0; GNU libgomp of GCC 9 or newer), which the fork guard of
// petakit5d._ext.core calls (cpp/common/pk5d/fork.hpp). Without it the guard is not built.
#include <omp.h>

int main() { return omp_pause_resource_all(omp_pause_soft) == 12345 ? 1 : 0; }
