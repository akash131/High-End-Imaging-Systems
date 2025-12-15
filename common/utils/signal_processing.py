"""
Signal processing utilities for medical imaging.
"""

import numpy as np
from typing import Tuple, Optional, Union
from enum import Enum


class WindowFunction(Enum):
    """Common window functions for signal processing."""
    RECTANGULAR = "rectangular"
    HAMMING = "hamming"
    HANNING = "hanning"
    BLACKMAN = "blackman"
    KAISER = "kaiser"
    GAUSSIAN = "gaussian"
    TUKEY = "tukey"


def apply_window(data: np.ndarray, window_type: WindowFunction,
                 axis: int = -1, **kwargs) -> np.ndarray:
    """
    Apply window function to data along specified axis.

    Args:
        data: Input data array
        window_type: Type of window function
        axis: Axis along which to apply window
        **kwargs: Additional window parameters (e.g., beta for Kaiser)

    Returns:
        Windowed data
    """
    n = data.shape[axis]

    if window_type == WindowFunction.RECTANGULAR:
        window = np.ones(n)
    elif window_type == WindowFunction.HAMMING:
        window = np.hamming(n)
    elif window_type == WindowFunction.HANNING:
        window = np.hanning(n)
    elif window_type == WindowFunction.BLACKMAN:
        window = np.blackman(n)
    elif window_type == WindowFunction.KAISER:
        beta = kwargs.get('beta', 5.0)
        window = np.kaiser(n, beta)
    elif window_type == WindowFunction.GAUSSIAN:
        std = kwargs.get('std', n / 6)
        x = np.arange(n) - n / 2
        window = np.exp(-0.5 * (x / std) ** 2)
    elif window_type == WindowFunction.TUKEY:
        alpha = kwargs.get('alpha', 0.5)
        window = _tukey_window(n, alpha)
    else:
        window = np.ones(n)

    # Reshape window for broadcasting
    shape = [1] * data.ndim
    shape[axis] = n
    window = window.reshape(shape)

    return data * window


def _tukey_window(n: int, alpha: float) -> np.ndarray:
    """Generate Tukey (cosine-tapered) window."""
    if alpha <= 0:
        return np.ones(n)
    if alpha >= 1:
        return np.hanning(n)

    x = np.linspace(0, 1, n)
    window = np.ones(n)

    # Left taper
    left_width = alpha / 2
    left_mask = x < left_width
    window[left_mask] = 0.5 * (1 + np.cos(np.pi * (x[left_mask] / left_width - 1)))

    # Right taper
    right_mask = x > (1 - left_width)
    window[right_mask] = 0.5 * (1 + np.cos(np.pi * ((x[right_mask] - 1 + left_width) / left_width)))

    return window


def zero_fill(data: np.ndarray, target_shape: Tuple[int, ...],
              center: bool = True) -> np.ndarray:
    """
    Zero-fill data to target shape (k-space interpolation).

    Args:
        data: Input data
        target_shape: Desired output shape
        center: If True, center data in output (for k-space)

    Returns:
        Zero-filled data
    """
    output = np.zeros(target_shape, dtype=data.dtype)

    # Calculate slice indices for centering
    slices_in = []
    slices_out = []

    for i, (current, target) in enumerate(zip(data.shape, target_shape)):
        if center:
            offset = (target - current) // 2
            slices_in.append(slice(None))
            slices_out.append(slice(offset, offset + current))
        else:
            slices_in.append(slice(min(current, target)))
            slices_out.append(slice(min(current, target)))

    output[tuple(slices_out)] = data[tuple(slices_in)]
    return output


def gaussian_filter_3d(data: np.ndarray, sigma: Union[float, Tuple[float, float, float]]
                       ) -> np.ndarray:
    """
    Apply 3D Gaussian smoothing filter.

    Args:
        data: 3D input array
        sigma: Standard deviation (scalar or per-axis tuple)

    Returns:
        Smoothed array
    """
    if np.isscalar(sigma):
        sigma = (sigma, sigma, sigma)

    # Create Gaussian kernels
    kernels = []
    for i, s in enumerate(sigma):
        if s > 0:
            # Kernel size: 6 sigma, rounded to odd number
            size = int(6 * s + 1) | 1
            x = np.arange(size) - size // 2
            kernel = np.exp(-0.5 * (x / s) ** 2)
            kernel /= kernel.sum()
        else:
            kernel = np.array([1.0])
        kernels.append(kernel)

    # Apply separable convolution
    result = data.astype(np.float64)

    for axis, kernel in enumerate(kernels):
        if len(kernel) > 1:
            result = np.apply_along_axis(
                lambda x: np.convolve(x, kernel, mode='same'),
                axis, result
            )

    return result


def edge_detection(data: np.ndarray, method: str = 'sobel') -> np.ndarray:
    """
    Detect edges in 2D or 3D image data.

    Args:
        data: Input image
        method: Edge detection method ('sobel', 'laplacian', 'canny')

    Returns:
        Edge magnitude image
    """
    if method == 'sobel':
        return _sobel_edges(data)
    elif method == 'laplacian':
        return _laplacian_edges(data)
    else:
        return _sobel_edges(data)


def _sobel_edges(data: np.ndarray) -> np.ndarray:
    """Compute Sobel edge magnitude."""
    # Sobel kernels
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / 8

    if data.ndim == 2:
        from scipy import ndimage
        gx = ndimage.convolve(data, sobel_x)
        gy = ndimage.convolve(data, sobel_y)
        return np.sqrt(gx**2 + gy**2)

    elif data.ndim == 3:
        # Apply 2D Sobel to each slice
        result = np.zeros_like(data)
        for i in range(data.shape[2]):
            from scipy import ndimage
            gx = ndimage.convolve(data[:, :, i], sobel_x)
            gy = ndimage.convolve(data[:, :, i], sobel_y)
            result[:, :, i] = np.sqrt(gx**2 + gy**2)
        return result

    return data


def _laplacian_edges(data: np.ndarray) -> np.ndarray:
    """Compute Laplacian edge detection."""
    # Laplacian kernel
    if data.ndim == 2:
        laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
        from scipy import ndimage
        return np.abs(ndimage.convolve(data, laplacian))

    elif data.ndim == 3:
        # 3D Laplacian
        laplacian_3d = np.zeros((3, 3, 3))
        laplacian_3d[1, 1, :] = 1
        laplacian_3d[1, :, 1] = 1
        laplacian_3d[:, 1, 1] = 1
        laplacian_3d[1, 1, 1] = -6
        from scipy import ndimage
        return np.abs(ndimage.convolve(data, laplacian_3d))

    return data


def fft_shift_2d(data: np.ndarray) -> np.ndarray:
    """Shift zero-frequency component to center of 2D spectrum."""
    return np.fft.fftshift(data)


def ifft_shift_2d(data: np.ndarray) -> np.ndarray:
    """Inverse of fft_shift_2d."""
    return np.fft.ifftshift(data)


def lowpass_filter(data: np.ndarray, cutoff: float,
                   filter_type: str = 'butterworth',
                   order: int = 2) -> np.ndarray:
    """
    Apply lowpass filter in frequency domain.

    Args:
        data: Input data (spatial domain)
        cutoff: Normalized cutoff frequency (0-1, where 1 is Nyquist)
        filter_type: Filter type ('butterworth', 'gaussian', 'ideal')
        order: Filter order (for Butterworth)

    Returns:
        Filtered data
    """
    # Transform to frequency domain
    fft_data = np.fft.fftn(data)
    fft_shifted = np.fft.fftshift(fft_data)

    # Create frequency grid
    shape = data.shape
    grids = [np.fft.fftfreq(s) for s in shape]
    mesh = np.meshgrid(*grids, indexing='ij')
    freq_magnitude = np.sqrt(sum(g**2 for g in mesh))
    freq_magnitude = np.fft.fftshift(freq_magnitude)

    # Normalize frequency
    max_freq = 0.5  # Nyquist
    normalized_freq = freq_magnitude / max_freq

    # Create filter
    if filter_type == 'ideal':
        h = (normalized_freq <= cutoff).astype(float)
    elif filter_type == 'gaussian':
        h = np.exp(-0.5 * (normalized_freq / cutoff) ** 2)
    else:  # butterworth
        h = 1 / (1 + (normalized_freq / cutoff) ** (2 * order))

    # Apply filter
    filtered_fft = fft_shifted * h

    # Transform back
    filtered = np.fft.ifftn(np.fft.ifftshift(filtered_fft))

    return np.real(filtered)


def normalize_intensity(data: np.ndarray, method: str = 'minmax',
                       percentile: Tuple[float, float] = (1, 99)) -> np.ndarray:
    """
    Normalize image intensity.

    Args:
        data: Input image
        method: Normalization method ('minmax', 'zscore', 'percentile')
        percentile: Percentile range for 'percentile' method

    Returns:
        Normalized image
    """
    if method == 'minmax':
        dmin, dmax = data.min(), data.max()
        if dmax > dmin:
            return (data - dmin) / (dmax - dmin)
        return np.zeros_like(data)

    elif method == 'zscore':
        mean, std = data.mean(), data.std()
        if std > 0:
            return (data - mean) / std
        return data - mean

    elif method == 'percentile':
        p_low, p_high = np.percentile(data, percentile)
        if p_high > p_low:
            result = (data - p_low) / (p_high - p_low)
            return np.clip(result, 0, 1)
        return np.zeros_like(data)

    return data


def resample_image(data: np.ndarray, target_shape: Tuple[int, ...],
                   order: int = 1) -> np.ndarray:
    """
    Resample image to target shape using interpolation.

    Args:
        data: Input image
        target_shape: Desired output shape
        order: Interpolation order (0=nearest, 1=linear, 3=cubic)

    Returns:
        Resampled image
    """
    from scipy import ndimage

    # Calculate zoom factors
    zoom_factors = [t / s for t, s in zip(target_shape, data.shape)]

    return ndimage.zoom(data, zoom_factors, order=order)
