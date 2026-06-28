// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2018-2025, The OpenROAD Authors

#include "mlSolver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <chrono>
// POSIX — for fork/exec/pipe/waitpid
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <fcntl.h>
namespace gpl {

MLSolver::MLSolver(int binCntX,
                   int binCntY,
                   float binSizeX,
                   float binSizeY,
                   const std::string& modelPath,
                   int lrDivisor)
    : binCntX_(binCntX),
      binCntY_(binCntY),
      binSizeX_(binSizeX),
      binSizeY_(binSizeY),
      modelPath_(modelPath)
{
  lrBinCntX_ = std::max(2, binCntX_ / lrDivisor);
  lrBinCntY_ = std::max(2, binCntY_ / lrDivisor);

  const float lrSizeX = binSizeX_ * (static_cast<float>(binCntX_) / lrBinCntX_);
  const float lrSizeY = binSizeY_ * (static_cast<float>(binCntY_) / lrBinCntY_);
  lrFft_ = std::make_unique<FFTSolver>(lrBinCntX_, lrBinCntY_, lrSizeX, lrSizeY);

  density_ = make2D(binCntX_, binCntY_);
  phiLrUp_ = make2D(binCntX_, binCntY_);
  phiFull_ = make2D(binCntX_, binCntY_);
  forceX_  = make2D(binCntX_, binCntY_);
  forceY_  = make2D(binCntX_, binCntY_);

  namespace fs = std::filesystem;
  scriptPath_ = fs::path(modelPath_).parent_path().string();
  if (scriptPath_.empty()) scriptPath_ = ".";

  const std::string scriptFull = scriptPath_ + "/ml_infer.py";

  if (!fs::exists(scriptFull)) {
    throw std::runtime_error("[MLSolver] ml_infer.py not found at: " + scriptFull);
  }
  if (!fs::exists(modelPath_)) {
    throw std::runtime_error("[MLSolver] Model not found: " + modelPath_);
  }

  std::cout << "[MLSolver] High-res grid : " << binCntX_ << "x" << binCntY_ << "\n";
  std::cout << "[MLSolver] Low-res  FFT  : " << lrBinCntX_ << "x" << lrBinCntY_
            << "  (divisor=" << lrDivisor << ")\n";
  std::cout << "[MLSolver] Spawning      : python3 " << scriptFull
            << " " << modelPath_ << "\n";

  int stdinPipe[2], stdoutPipe[2];
  if (pipe(stdinPipe) != 0 || pipe(stdoutPipe) != 0)
    throw std::runtime_error("[MLSolver] pipe() failed");
  fcntl(stdinPipe[0],  F_SETPIPE_SZ, 8 * 1024 * 1024);
  fcntl(stdinPipe[1],  F_SETPIPE_SZ, 8 * 1024 * 1024);
  fcntl(stdoutPipe[0], F_SETPIPE_SZ, 8 * 1024 * 1024);
  fcntl(stdoutPipe[1], F_SETPIPE_SZ, 8 * 1024 * 1024);
  pyPid_ = fork();
  if (pyPid_ < 0)
    throw std::runtime_error("[MLSolver] fork() failed");

  if (pyPid_ == 0) {
    dup2(stdinPipe[0], STDIN_FILENO);
    dup2(stdoutPipe[1], STDOUT_FILENO);
    close(stdinPipe[1]);
    close(stdoutPipe[0]);
    close(stdinPipe[0]);
    close(stdoutPipe[1]);

    execlp("python3", "python3", scriptFull.c_str(), modelPath_.c_str(), nullptr);
    perror("[MLSolver] execlp python3 failed");
    _exit(1);
  }

  close(stdinPipe[0]);
  close(stdoutPipe[1]);

  pyStdin_ = fdopen(stdinPipe[1], "wb");
  pyStdout_ = fdopen(stdoutPipe[0], "rb");

  if (!pyStdin_ || !pyStdout_)
    throw std::runtime_error("[MLSolver] fdopen() failed");

  std::cout << "[MLSolver] Python process PID=" << pyPid_
            << " — waiting for model load...\n";

  int32_t ready = -1;
  if (fread(&ready, sizeof(int32_t), 1, pyStdout_) != 1 || ready != 0)
    throw std::runtime_error(
        "[MLSolver] Python process failed to start. Check that torch is installed: pip3 install torch");

  std::cout << "[MLSolver] Model loaded and ready.\n";
}

MLSolver::~MLSolver()
{
  if (pyStdin_) {
    fclose(pyStdin_);
    pyStdin_ = nullptr;
  }
  if (pyStdout_) {
    fclose(pyStdout_);
    pyStdout_ = nullptr;
  }
  if (pyPid_ > 0) {
    waitpid(pyPid_, nullptr, 0);
    pyPid_ = -1;
  }
}

void MLSolver::updateDensity(int x, int y, float density)
{
  density_[x][y] = density;
}

void MLSolver::solve()
{
  using clk = std::chrono::steady_clock;
  auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };

  auto t0 = clk::now();

  accumulateLrDensity();
  auto t1 = clk::now();

  lrFft_->solve();
  auto t2 = clk::now();

  upsampleLrPhi();
  auto t3 = clk::now();

  double phiSum = 0.0;
  double phiSqSum = 0.0;
  const int N = binCntX_ * binCntY_;

  for (int x = 0; x < binCntX_; x++) {
    for (int y = 0; y < binCntY_; y++) {
      const float phi = phiLrUp_[x][y];
      phiSum += phi;
      phiSqSum += phi * phi;
    }
  }

  const float phiMean = static_cast<float>(phiSum / N);
  const float phiStd = std::max(
      1e-6f,
      static_cast<float>(std::sqrt(phiSqSum / N - (phiSum / N) * (phiSum / N))));
  auto t4 = clk::now();

  callInference(phiMean, phiStd);
  auto t5 = clk::now();

  computeForcesFromPhi();
  auto t6 = clk::now();

  std::ofstream log("/tmp/mlsolver_timing.log", std::ios::app);
  log << "[MLSolver Timing] "
      << "accumulate_ms=" << ms(t0, t1) << " "
      << "fft_ms="        << ms(t1, t2) << " "
      << "upsample_ms="   << ms(t2, t3) << " "
      << "stats_ms="      << ms(t3, t4) << " "
      << "ml_ms="         << ms(t4, t5) << " "
      << "forces_ms="     << ms(t5, t6) << " "
      << "total_ms="      << ms(t0, t6) << "\n";
  log.flush();
}

void MLSolver::callInference(float phiMean, float phiStd)
{
  using clk = std::chrono::steady_clock;
  auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };

  auto t0 = clk::now();

  const int32_t W = static_cast<int32_t>(binCntX_);
  const int32_t H = static_cast<int32_t>(binCntY_);

  fwrite(&W, sizeof(int32_t), 1, pyStdin_);
  fwrite(&H, sizeof(int32_t), 1, pyStdin_);
  auto t1 = clk::now();

  std::vector<float> buf(2 * H * W);

  for (int y = 0; y < binCntY_; y++) {
    for (int x = 0; x < binCntX_; x++) {
      const int idx = y * binCntX_ + x;
      const float phi = (phiLrUp_[x][y] - phiMean) / phiStd;

      buf[0 * H * W + idx] = phi;
      buf[1 * H * W + idx] = density_[x][y];
    }
  }
  auto t2 = clk::now();

  fwrite(buf.data(), sizeof(float), buf.size(), pyStdin_);
  fflush(pyStdin_);
  auto t3 = clk::now();

  int32_t M = 0;
  if (fread(&M, sizeof(int32_t), 1, pyStdout_) != 1)
    throw std::runtime_error("[MLSolver] Pipe read failed (header)");
  auto t4 = clk::now();

  if (M != H * W)
    throw std::runtime_error("[MLSolver] Unexpected output size from python");

  std::vector<float> outBuf(M);
  if (fread(outBuf.data(), sizeof(float), M, pyStdout_) != static_cast<size_t>(M))
    throw std::runtime_error("[MLSolver] Pipe read failed (data)");
  auto t5 = clk::now();

  for (int y = 0; y < binCntY_; y++) {
    for (int x = 0; x < binCntX_; x++) {
      const float phiRes = outBuf[y * binCntX_ + x];
      phiFull_[x][y] = phiLrUp_[x][y] + phiRes * phiStd;
    }
  }
  auto t6 = clk::now();

  std::ofstream log("/tmp/mlsolver_timing.log", std::ios::app);
  log << "[MLSolver Pipe] "
      << "header_write_ms="  << ms(t0, t1) << " "
      << "pack_ms="          << ms(t1, t2) << " "
      << "payload_write_ms=" << ms(t2, t3) << " "
      << "header_read_ms="   << ms(t3, t4) << " "
      << "payload_read_ms="  << ms(t4, t5) << " "
      << "unpack_ms="        << ms(t5, t6) << " "
      << "call_total_ms="    << ms(t0, t6) << "\n";
  log.flush();
}

std::pair<float, float> MLSolver::getElectroForce(int x, int y) const
{
  return {forceX_[x][y], forceY_[x][y]};
}

float MLSolver::getElectroPhi(int x, int y) const
{
  return phiFull_[x][y];
}

void MLSolver::dumpGridToCSV(const std::string& filename) const
{
  std::ofstream out(filename);
  out << "ix,iy,x_um,y_um,density,phi_lr_up,phi_full,force_x,force_y\n";
  for (int ix = 0; ix < binCntX_; ++ix) {
    for (int iy = 0; iy < binCntY_; ++iy) {
      out << ix << "," << iy << "," << std::fixed << std::setprecision(4)
          << ix * binSizeX_ << "," << iy * binSizeY_ << "," << std::setprecision(6)
          << density_[ix][iy] << "," << phiLrUp_[ix][iy] << "," << phiFull_[ix][iy]
          << "," << forceX_[ix][iy] << "," << forceY_[ix][iy] << "\n";
    }
  }
}

void MLSolver::accumulateLrDensity()
{
  auto lrSum = make2D(lrBinCntX_, lrBinCntY_);
  auto lrCount = std::vector<std::vector<int>>(lrBinCntX_, std::vector<int>(lrBinCntY_, 0));

  for (int x = 0; x < binCntX_; x++) {
    const int lx = std::clamp(
        static_cast<int>(static_cast<float>(x) * lrBinCntX_ / binCntX_), 0, lrBinCntX_ - 1);
    for (int y = 0; y < binCntY_; y++) {
      const int ly = std::clamp(
          static_cast<int>(static_cast<float>(y) * lrBinCntY_ / binCntY_), 0, lrBinCntY_ - 1);
      lrSum[lx][ly] += density_[x][y];
      lrCount[lx][ly] += 1;
    }
  }

  for (int lx = 0; lx < lrBinCntX_; lx++)
    for (int ly = 0; ly < lrBinCntY_; ly++)
      lrFft_->updateDensity(lx, ly, lrCount[lx][ly] > 0 ? lrSum[lx][ly] / lrCount[lx][ly] : 0.0f);
}

void MLSolver::upsampleLrPhi()
{
  for (int x = 0; x < binCntX_; x++) {
    const float fx = (static_cast<float>(x) + 0.5f) * lrBinCntX_ / binCntX_ - 0.5f;
    for (int y = 0; y < binCntY_; y++) {
      const float fy = (static_cast<float>(y) + 0.5f) * lrBinCntY_ / binCntY_ - 0.5f;
      phiLrUp_[x][y] = bilinearSampleFft(lrFft_.get(), lrBinCntX_, lrBinCntY_, fx, fy);
    }
  }
}

void MLSolver::computeForcesFromPhi()
{
  const float invTwoDx = 1.0f / (2.0f * binSizeX_);
  const float invTwoDy = 1.0f / (2.0f * binSizeY_);

  for (int x = 0; x < binCntX_; x++) {
    const int xm = std::max(0, x - 1);
    const int xp = std::min(binCntX_ - 1, x + 1);
    for (int y = 0; y < binCntY_; y++) {
      const int ym = std::max(0, y - 1);
      const int yp = std::min(binCntY_ - 1, y + 1);
      forceX_[x][y] = -(phiFull_[xp][y] - phiFull_[xm][y]) * invTwoDx;
      forceY_[x][y] = -(phiFull_[x][yp] - phiFull_[x][ym]) * invTwoDy;
    }
  }
}

float MLSolver::bilinearSampleFft(const FFTSolver* fft, int gw, int gh, float fx, float fy) const
{
  const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, gw - 1);
  const int x1 = std::clamp(x0 + 1, 0, gw - 1);
  const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, gh - 1);
  const int y1 = std::clamp(y0 + 1, 0, gh - 1);

  const float tx = fx - std::floor(fx);
  const float ty = fy - std::floor(fy);

  return (1 - tx) * (1 - ty) * fft->getElectroPhi(x0, y0)
       + tx * (1 - ty) * fft->getElectroPhi(x1, y0)
       + (1 - tx) * ty * fft->getElectroPhi(x0, y1)
       + tx * ty * fft->getElectroPhi(x1, y1);
}

}  // namespace gpl
