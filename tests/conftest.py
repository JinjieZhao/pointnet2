import os

# Exercise the portable kernels even on developer machines with compiled ops.
os.environ["POINTNET2_FORCE_TF"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
