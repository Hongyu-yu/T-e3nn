#include <ATen/Context.h>
#include <ATen/ops/allclose.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#include <torch/script.h>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double micros(Clock::duration duration) {
  return std::chrono::duration<double, std::micro>(duration).count();
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const auto middle = values.size() / 2;
  return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

void dump_array(const char* name, const std::vector<double>& values) {
  std::cout << ",\"" << name << "\":[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      std::cout << ",";
    }
    std::cout << values[i];
  }
  std::cout << "]";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "Usage: aoti_runner package.pt2 fixture.pt input_count warmup steps\n";
    return 2;
  }
  try {
    c10::cuda::CUDAGuard device(0);
    c10::NoGradGuard no_grad;
    at::globalContext().setAllowTF32CuBLAS(false);
    at::globalContext().setAllowTF32CuDNN(false);
    at::globalContext().setDeterministicAlgorithms(true, false);

    const auto input_count = std::stoul(argv[3]);
    const auto warmup = std::stoul(argv[4]);
    const auto steps = std::stoul(argv[5]);
    TORCH_CHECK(steps > 0, "Steps must be positive");
    auto archive = torch::jit::load(argv[2]);
    auto fixtures = archive.forward({}).toTuple();
    std::vector<at::Tensor> inputs;
    std::vector<at::Tensor> expected;
    for (std::size_t i = 0; i < fixtures->elements().size(); ++i) {
      auto& array = i < input_count ? inputs : expected;
      array.push_back(fixtures->elements()[i].toTensor().to(at::kCUDA));
    }

    torch::inductor::AOTIModelPackageLoader loader(argv[1]);
    auto run = [&]() { return loader.run(inputs); };
    auto result = run();
    TORCH_CHECK(result.size() == expected.size(), "Wrong number of AOTI outputs");
    for (std::size_t i = 0; i < result.size(); ++i) {
      TORCH_CHECK(at::allclose(result[i], expected[i], 1.3e-6, 1e-5), "AOTI C++ output differs at index ", i);
    }
    result.clear();
    for (std::size_t i = 0; i < warmup; ++i) {
      run();
    }
    c10::cuda::device_synchronize();

    std::vector<double> host, wall, stream;
    host.reserve(steps);
    wall.reserve(steps);
    stream.reserve(steps);
    for (std::size_t i = 0; i < steps; ++i) {
      const auto start = Clock::now();
      auto output = run();
      const auto submitted = Clock::now();
      c10::cuda::device_synchronize();
      host.push_back(micros(submitted - start));
      wall.push_back(micros(Clock::now() - start));
    }

    c10::cuda::CUDAEvent before(cudaEventDefault), after(cudaEventDefault);
    before.record();
    after.record();
    after.synchronize();
    for (std::size_t i = 0; i < steps; ++i) {
      before.record();
      auto output = run();
      after.record();
      after.synchronize();
      stream.push_back(before.elapsed_time(after) * 1000);
    }
    std::cout << std::setprecision(10) << "{\"host_us\":" << median(host) << ",\"wall_us\":" << median(wall)
              << ",\"stream_us\":" << median(stream) << ",\"cpp_verified_against_python_loader\":true";
    dump_array("times_host_us", host);
    dump_array("times_wall_us", wall);
    dump_array("times_stream_us", stream);
    std::cout << "}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
