import numpy as np

def simple_conv2d(input_matrix: np.ndarray, kernel: np.ndarray, padding: int, stride: int):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    # Your code here
    padded_input = np.pad(input_matrix, pad_width = padding)
    output_height = (input_height + 2*padding - kernel_height) // stride + 1
    output_width = (input_width + 2*padding - kernel_width) // stride + 1

    output_matrix = np.zeros((output_height, output_width))

    for i in range(0, output_height):
        for j in range(0, output_width):
            x_start = i * stride
            x_end = x_start + kernel_height
            y_start = j * stride
            y_end = y_start + kernel_width

            output_matrix[i,j] = np.sum(padded_input[x_start:x_end,y_start:y_end] * kernel)
    
    return output_matrix
