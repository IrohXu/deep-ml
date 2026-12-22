def sparse_dot_product(vec1, vec2):
    # vec1 and vec2 are lists of numbers of equal length
    # return their dot product
    dict1 = {}
    dict2 = {}

    for i in range(0, len(vec1)):
        if vec1[i] != 0:
            dict1[i] = vec1[i]
    
    for i in range(0, len(vec2)):
        if vec2[i] != 0:
            dict2[i] = vec2[i]

    output = 0
    for key in dict1:
        if key in dict2:
            output += dict1[key] * dict2[key]
    
    return output