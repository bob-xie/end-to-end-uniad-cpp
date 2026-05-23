cmake_minimum_required(VERSION 3.14)
project(DIVER VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_BUILD_TYPE Release)

find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${TORCH_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
)

file(GLOB_RECURSE SOURCES "src/*.cpp")
file(GLOB_RECURSE HEADERS "include/*.h")

add_library(diver_lib STATIC ${SOURCES} ${HEADERS})
target_link_libraries(diver_lib ${TORCH_LIBRARIES} ${OpenCV_LIBS} Eigen3::Eigen)

add_executable(diver_train tools/train.cpp)
target_link_libraries(diver_train diver_lib)

add_executable(diver_test tools/test.cpp)
target_link_libraries(diver_test diver_lib)

add_executable(diver_inference tools/inference.cpp)
target_link_libraries(diver_inference diver_lib)

install(TARGETS diver_lib diver_train diver_test diver_inference
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/ DESTINATION include)
