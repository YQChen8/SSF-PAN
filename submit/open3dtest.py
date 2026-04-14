import open3d as o3d
import numpy as np
import time

# 创建一个Visualizer对象
vis = o3d.visualization.Visualizer()
vis.create_window()

# 创建一个示例点云
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(np.random.rand(1000, 3))

# 将点云添加到Visualizer中
# vis.add_geometry(pcd)

# 设置绘制选项
opt = vis.get_render_option()
opt.background_color = np.asarray([255, 255, 255])  # 黑色背景

# 进行多次刷新显示
for _ in range(100):
    # 更新点云数据
    pcd.points = o3d.utility.Vector3dVector(np.random.rand(8192, 3))
    
    # 更新Visualizer
    vis.add_geometry(pcd)
    vis.update_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()
    
    # 控制刷新频率
    # time.sleep(0.1)

# 关闭窗口
vis.destroy_window()
