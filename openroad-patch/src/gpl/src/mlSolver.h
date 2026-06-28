// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2018-2025, The OpenROAD Authors

#pragma once

#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "densitySolver.h"
#include "fftSolver.h"

namespace gpl {

// -------------------------------------------------------
//  MLSolver  —  persistent-subprocess ML inference
//
//  Avoids linking LibTorch (abseil conflict with OR-Tools).
//  A single python3 process is spawned at construction and
//  kept alive for the entire placement run via stdin/stdout
//  pipes.  Each solve() call:
//
//    1. Run low-res FFTSolver
//    2. Bilinear upsample phi_lr → full resolution
//    3. Compute global normalisation stats for phi_lr_up
//    4. Build 2-channel input for python:
//         ch0 = (phi_lr_up - phi_mean) / phi_std
//         ch1 = raw density rho
//    5. Write [int32 W][int32 H][2*H*W float32] to pipe
//    6. Python reconstructs the full v2 8-channel model input
//       and phi_lr_16 bottleneck context
//    7. Read back [int32 M][M float32] residual phi (normalised)
//    8. Denormalise: phiFull = phiLrUp + phi_res * phi_std
//    9. Forces via central finite differences on phiFull
//
//  Protocol (binary):
//    C++ → Python : [int32 W][int32 H][2*H*W x float32]
//    Python → C++ : [int32 M][M x float32]   (M = H*W)
//
//  ml_infer.py must live in the same directory as model.pt
//
//  Tcl:
//    global_placement -use_ml_solver
//                     -ml_model_path model.pt
//                    [-ml_lr_divisor 4]
// -------------------------------------------------------
class MLSolver : public DensitySolver
{
 public:
  MLSolver(int binCntX,
           int binCntY,
           float binSizeX,
           float binSizeY,
           const std::string& modelPath,
           int lrDivisor = 4);

  ~MLSolver();

  MLSolver(const MLSolver&)            = delete;
  MLSolver& operator=(const MLSolver&) = delete;

  void updateDensity(int x, int y, float density) override;
  void solve() override;

  std::pair<float, float> getElectroForce(int x, int y) const override;
  float                   getElectroPhi  (int x, int y) const override;

  int   binCntX()  const override { return binCntX_;  }
  int   binCntY()  const override { return binCntY_;  }
  float binSizeX() const override { return binSizeX_; }
  float binSizeY() const override { return binSizeY_; }

  void        dumpGridToCSV(const std::string& filename) const override;
  const char* name()         const override { return "ML+FFT"; }

 private:
  int   binCntX_  = 0;
  int   binCntY_  = 0;
  float binSizeX_ = 0;
  float binSizeY_ = 0;

  int lrBinCntX_ = 0;
  int lrBinCntY_ = 0;
  std::unique_ptr<FFTSolver> lrFft_;

  // Full-resolution 2D arrays [x][y]
  std::vector<std::vector<float>> density_;
  std::vector<std::vector<float>> phiLrUp_;
  std::vector<std::vector<float>> phiFull_;
  std::vector<std::vector<float>> forceX_;
  std::vector<std::vector<float>> forceY_;

  // Persistent subprocess
  std::string modelPath_;
  std::string scriptPath_;
  pid_t       pyPid_    = -1;
  FILE*       pyStdin_  = nullptr;  // C++ writes → python stdin
  FILE*       pyStdout_ = nullptr;  // C++ reads  ← python stdout

  void accumulateLrDensity();
  void upsampleLrPhi();
  void callInference(float phiMean, float phiStd);
  void computeForcesFromPhi();

  float bilinearSampleDensity(float fx, float fy) const;
  float bilinearSampleFft(const FFTSolver* fft,
                          int gw, int gh,
                          float fx, float fy) const;

  static std::vector<std::vector<float>> make2D(int nx, int ny)
  {
    return std::vector<std::vector<float>>(
        nx, std::vector<float>(ny, 0.0f));
  }
};

}  // namespace gpl
