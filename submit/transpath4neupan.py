# import math

# def txt_to_theta(input_file, output_file):
#     # 读取文件
#     with open(input_file, 'r') as f:
#         lines = f.readlines()

#     # 解析成 float 列表
#     points = [list(map(float, line.strip().split())) for line in lines]

#     # 计算 theta
#     thetas = []
#     n = len(points)
#     for i in range(n):
#         if i + 1 < n:
#             x1, y1 = points[i][0], points[i][1]
#             x2, y2 = points[i+1][0], points[i+1][1]
#             theta = math.atan2(y2 - y1, x2 - x1)
#         else:
#             # 最后两行无法计算，用前一行或保持不变
#             theta = 0.0
#         thetas.append(theta)

#     # 替换 z 为 theta
#     for i in range(n):
#         points[i][2] = thetas[i]

#     # 写入新文件
#     with open(output_file, 'w') as f:
#         for p in points:
#             f.write(f"{p[0]}\t{p[1]}\t{p[2]}\n")

# # 使用示例
# txt_to_theta("submit/ref_path_Town03.txt", "submit/ref_path_Town03_NeuPAN.txt")
import math

def txt_to_theta(input_file, output_file, tol=1e-6):
    # 读取文件
    with open(input_file, 'r') as f:
        lines = f.readlines()

    # 解析成 float 列表
    points = [list(map(float, line.strip().split())) for line in lines]

    cleaned_points = []
    thetas = []
    n = len(points)

    for i in range(n):
        if i == 0:
            # 第一个点保留
            cleaned_points.append(points[i])
            continue

        x1, y1 = cleaned_points[-1][0], cleaned_points[-1][1]
        x2, y2 = points[i][0], points[i][1]

        # 判断是否与上一个点重复/过近
        if math.hypot(x2 - x1, y2 - y1) < tol:
            # 跳过重复点
            continue

        # 计算方向角 theta
        theta = math.atan2(y2 - y1, x2 - x1)

        # 更新上一个点的 theta
        cleaned_points[-1][2] = theta

        # 添加当前点
        points[i][2] = theta
        cleaned_points.append(points[i])

    # 如果最后一个点没算到方向，就默认 0.0
    if cleaned_points:
        cleaned_points[-1][2] = cleaned_points[-2][2] if len(cleaned_points) > 1 else 0.0

    # 写入新文件
    with open(output_file, 'w') as f:
        for p in cleaned_points:
            f.write(f"{p[0]}\t{p[1]}\t{p[2]}\n")

    print(f"原始点数: {n}, 清理后点数: {len(cleaned_points)}")

# 使用示例
txt_to_theta("submit/ref_path_Town03.txt", "submit/ref_path_Town03_NeuPAN.txt")
