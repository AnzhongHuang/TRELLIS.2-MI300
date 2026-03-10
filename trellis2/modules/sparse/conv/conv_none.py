from .. import SparseTensor


def _raise_backend_error() -> None:
    raise RuntimeError(
        "No sparse convolution backend is available. "
        "Install `flex_gemm`, `spconv`, or `torchsparse`, or set "
        "`SPARSE_CONV_BACKEND` to a backend that exists in your environment."
    )


def sparse_conv3d_init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
    _raise_backend_error()


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    _raise_backend_error()


def sparse_inverse_conv3d_init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, bias=True, indice_key=None):
    _raise_backend_error()


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    _raise_backend_error()
