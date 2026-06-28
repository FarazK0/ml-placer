// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2018-2025, The OpenROAD Authors

#pragma once

#include <string>
#include <utility>

namespace gpl {

class DensitySolver
{
 public:
  virtual ~DensitySolver() = default;

  virtual void updateDensity(int x, int y, float density) = 0;
  virtual void solve() = 0;

  virtual std::pair<float, float> getElectroForce(int x, int y) const = 0;
  virtual float getElectroPhi(int x, int y) const = 0;

  virtual int binCntX() const = 0;
  virtual int binCntY() const = 0;
  virtual float binSizeX() const = 0;
  virtual float binSizeY() const = 0;

  virtual void dumpGridToCSV(const std::string& filename) const = 0;
  virtual const char* name() const = 0;
};

}  // namespace gpl