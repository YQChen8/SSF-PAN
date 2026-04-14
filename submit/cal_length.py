import math

def calculate_distance(point1, point2):
    """Calculate the Euclidean distance between two 3D points."""
    return math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2 + (point2[2] - point1[2])**2)

def read_trajectory_file(filename):
    """Read 3D trajectory points from a file."""
    points = []
    with open(filename, 'r') as file:
        l = 1
        for line in file:
            print(l)
            x, y, z = map(float, line.strip().split())
            points.append((x, y, z))
            l+=1
    return points

def calculate_trajectory_length(points):
    """Calculate the total length of the 3D trajectory."""
    total_length = 0
    for i in range(1, len(points)):
        total_length += calculate_distance(points[i-1], points[i])
    return total_length

# Main function to read the file and calculate trajectory length
filename = 'submit/ref_path_Town03.txt'  # Replace with your file path
points = read_trajectory_file(filename)
trajectory_length = calculate_trajectory_length(points)

print(f"Total trajectory length: {trajectory_length}")
