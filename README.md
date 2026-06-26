# ml-placer
Replacing the FFT-based Poisson solver in OpenROAD's RePlAce global placer with a patch-based residual U-Net. The ML solver predicts a scalar potential residual over the electrostatic density field; forces are recovered via finite differences in C++
