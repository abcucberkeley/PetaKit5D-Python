# The CPU FFT: MATLAB's fft driver and the half-spectrum transforms (BSD-3), with pocketfft (BSD-3,
# third_party/pocketfft) built in as the default ("permissive") backend. The "exact" backend loads FFTW 3.3.8
# libraries built with MATLAB's codelets (GPL), which the project doesn't ship, at run time by path
# (PETAKIT5D_FFTW): the build neither builds nor links FFTW, and no file of it includes fftw3.h.
add_library(pk5d_fft_driver STATIC backend.cpp driver.cpp pocketfft_api.cpp halfspec.cpp)
target_include_directories(pk5d_fft_driver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
                           PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pocketfft)
target_link_libraries(pk5d_fft_driver PRIVATE pk5d_flags pk5d_openmp pk5d_common)
set_target_properties(pk5d_fft_driver PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden)
find_package(Threads REQUIRED)
target_link_libraries(pk5d_fft_driver PUBLIC Threads::Threads)
if(NOT WIN32)
    target_link_libraries(pk5d_fft_driver PUBLIC ${CMAKE_DL_LIBS})
endif()
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # pocketfft's vector types need GCC's or Clang's vector extensions: with MSVC every line runs alone (the
    # same bits, slower); build with clang-cl for the vectors (docs/decisions/0006-fft-backends.md)
    message(STATUS "petakit5d fft: MSVC builds pocketfft without vectors; clang-cl builds it with them")
endif()

pk5d_add_extension(fft module.cpp LIBRARIES pk5d_fft_driver)
