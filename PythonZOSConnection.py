import clr, os, winreg
import scipy.io as sio
import torch
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 在 import pyplot 之前设置
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from itertools import islice
from fresnel_utils import (
    zero_padding_complex,
    check_aliasing_condition,
    two_step_prop,
    two_step_prop_torch
    )

# This boilerplate requires the 'pythonnet' module.
# The following instructions are for installing the 'pythonnet' module via pip:
#    1. Ensure you are running a Python version compatible with PythonNET. Check the article "ZOS-API using Python.NET" or
#    "Getting started with Python" in our knowledge base for more details.
#    2. Install 'pythonnet' from pip via a command prompt (type 'cmd' from the start menu or press Windows + R and type 'cmd' then enter)
#
#        python -m pip install pythonnet

# determine the Zemax working directory
aKey = winreg.OpenKey(winreg.ConnectRegistry(None, winreg.HKEY_CURRENT_USER), r"Software\Zemax", 0, winreg.KEY_READ)
zemaxData = winreg.QueryValueEx(aKey, 'ZemaxRoot')
NetHelper = os.path.join(os.sep, zemaxData[0], r'ZOS-API\Libraries\ZOSAPI_NetHelper.dll')
winreg.CloseKey(aKey)

# add the NetHelper DLL for locating the OpticStudio install folder
clr.AddReference(NetHelper)
import ZOSAPI_NetHelper

pathToInstall = ''
# uncomment the following line to use a specific instance of the ZOS-API assemblies
#pathToInstall = r'C:\C:\Program Files\Zemax OpticStudio'

# connect to OpticStudio
success = ZOSAPI_NetHelper.ZOSAPI_Initializer.Initialize(pathToInstall);

zemaxDir = ''
if success:
    zemaxDir = ZOSAPI_NetHelper.ZOSAPI_Initializer.GetZemaxDirectory();
    print('Found OpticStudio at:   %s' + zemaxDir);
else:
    raise Exception('Cannot find OpticStudio')

# load the ZOS-API assemblies
clr.AddReference(os.path.join(os.sep, zemaxDir, r'ZOSAPI.dll'))
clr.AddReference(os.path.join(os.sep, zemaxDir, r'ZOSAPI_Interfaces.dll'))
import ZOSAPI

TheConnection = ZOSAPI.ZOSAPI_Connection()
if TheConnection is None:
    raise Exception("Unable to intialize NET connection to ZOSAPI")

TheApplication = TheConnection.ConnectAsExtension(0)
if TheApplication is None:
    raise Exception("Unable to acquire ZOSAPI application")

if TheApplication.IsValidLicenseForAPI == False:
    raise Exception("License is not valid for ZOSAPI use.  Make sure you have enabled 'Programming > Interactive Extension' from the OpticStudio GUI.")

TheSystem = TheApplication.PrimarySystem
if TheSystem is None:
    raise Exception("Unable to acquire Primary system")

def reshape(data, x, y, transpose = False):
    """Converts a System.Double[,] to a 2D list for plotting or post processing
    
    Parameters
    ----------
    data      : System.Double[,] data directly from ZOS-API 
    x         : x width of new 2D list [use var.GetLength(0) for dimension]
    y         : y width of new 2D list [use var.GetLength(1) for dimension]
    transpose : transposes data; needed for some multi-dimensional line series data
    
    Returns
    -------
    res       : 2D list; can be directly used with Matplotlib or converted to
                a numpy array using numpy.asarray(res)
    """
    if type(data) is not list:
        data = list(data)
    var_lst = [y] * x;
    it = iter(data)
    res = [list(islice(it, i)) for i in var_lst]
    if transpose:
        return self.transpose(res);
    return res
    
def transpose(data):
    """Transposes a 2D list (Python3.x or greater).  
    
    Useful for converting mutli-dimensional line series (i.e. FFT PSF)
    
    Parameters
    ----------
    data      : Python native list (if using System.Data[,] object reshape first)    
    
    Returns
    -------
    res       : transposed 2D list
    """
    if type(data) is not list:
        data = list(data)
    return list(map(list, zip(*data)))

print('Connected to OpticStudio')

# The connection should now be ready to use.  For example:
print('Serial #: ', TheApplication.SerialCode)
# 自动寻找系统中可用的中文字体
def set_chinese_font():
    # Windows 常见中文字体候选列表
    chinese_fonts = [
        'Microsoft YaHei',  # 微软雅黑
        'SimHei',  # 黑体
        'SimSun',  # 宋体
        'KaiTi',  # 楷体
        'FangSong',  # 仿宋
    ]

    available = {f.name for f in fm.fontManager.ttflist}

    for font in chinese_fonts:
        if font in available:
            matplotlib.rcParams['font.family'] = font
            print(f"已使用字体: {font}")
            return font

    # 若以上都没有，直接指定字体文件路径
    font_paths = [
        r'C:\Windows\Fonts\msyh.ttc',  # 微软雅黑
        r'C:\Windows\Fonts\simhei.ttf',  # 黑体
        r'C:\Windows\Fonts\simsun.ttc',  # 宋体
    ]
    for path in font_paths:
        import os
        if os.path.exists(path):
            font_prop = fm.FontProperties(fname=path)
            matplotlib.rcParams['font.family'] = font_prop.get_name()
            fm.fontManager.addfont(path)
            print(f"已加载字体文件: {path}")
            return path

    print("⚠️ 未找到中文字体，汉字可能显示为方块")
    return None
set_chinese_font()
matplotlib.rcParams['axes.unicode_minus'] = False  # 修复负号显示
# ============================================================
# 2. 参数设置
# ============================================================
N_zernike = 37       # 用于波面拟合的 Zernike 系数
zeniken = 9          # Zernike 项数
zerniken_start = 1   # 需要提取的 Zernike 项的开头
# ============================================================
# 3. 加载文件
# ============================================================
TheSystem = TheApplication.PrimarySystem
sampleDir = TheApplication.SamplesDir
testFile = os.path.join(sampleDir, "JWSTwithapeaturNSC.zmx")
TheSystem.LoadFile(testFile, False)
print(f"已加载文件: {testFile}")
# ============================================================
# 4. 创建分析对象
# ============================================================
wavefront_analysis = TheSystem.Analyses.New_Analysis(
    ZOSAPI.Analysis.AnalysisIDM.WavefrontMap
)
PSF_analysis = TheSystem.Analyses.New_Analysis(
    ZOSAPI.Analysis.AnalysisIDM.HuygensPsf
)
# ============================================================
# 5. 波前图设置
# ============================================================
wavefront_settings = wavefront_analysis.GetSettings()
wavefront_settings.Sampling = ZOSAPI.Analysis.SampleSizes.S_512x512
wavefront_settings.ShowAs = ZOSAPI.Analysis.ShowAs.FalseColor
wavefront_settings.UseExitPupil = False
# ============================================================
# 6. PSF 设置
# ============================================================
PSF_settings = PSF_analysis.GetSettings()
PSF_settings.PupilSampleSize  = ZOSAPI.Analysis.SampleSizes.S_256x256
PSF_settings.ImageSampleSize  = ZOSAPI.Analysis.SampleSizes.S_512x512
PSF_settings.ImageDelta       = 8
PSF_settings.ShowAsType       = ZOSAPI.Analysis.HuygensShowAsTypes.InverseGreyScale
PSF_settings.Normalize        = True
PSF_settings.UseCentroid      = False
# ============================================================
# 7. 提取系统表面信息
# ============================================================
nscSurface = TheSystem.NCE      # NSC 编辑器
LDESurface = TheSystem.LDE      # 镜头数据编辑器
# ============================================================
# 8. 获取初始波前图（镜面随机移动后）
# ============================================================
wavefront_analysis.ApplyAndWaitForCompletion()
wavefront_results = wavefront_analysis.GetResults()
wavefront_data = wavefront_results.GetDataGrid(0)
# 获取网格尺寸
nx = wavefront_data.Nx  # 列数
ny = wavefront_data.Ny  # 行数
wavefront_matrix_focus = np.array(list(wavefront_data.Values), dtype=float)
# 将 NaN 替换为 0（对应 MATLAB 的 isnan + 赋零）
wavefront_matrix_focus = np.nan_to_num(wavefront_matrix_focus, nan=0.0)
# ✅ 变成二维
wavefront_matrix_focus = wavefront_matrix_focus.reshape(ny, nx)
# ============================================================
# 9. 引入离焦量（修改第12行厚度）
# ============================================================
scGroup = LDESurface.GetRowAt(12)
temp_focus = scGroup.Thickness   # 保存原始厚度
scGroup.Thickness = 10.0         # 设置离焦量 10mm
# ============================================================
# 10. 获取离焦后波前图
# ============================================================
wavefront_analysis.ApplyAndWaitForCompletion()
wavefront_results = wavefront_analysis.GetResults()
wavefront_data = wavefront_results.GetDataGrid(0)
wavefront_matrix_de = np.array(list(wavefront_data.Values), dtype=float)
wavefront_matrix_de = np.nan_to_num(wavefront_matrix_de, nan=0.0)
wavefront_matrix_de = wavefront_matrix_de.reshape(ny, nx)  # ✅ reshape
# 计算波前差
wavefront_matrix_deta = wavefront_matrix_de - wavefront_matrix_focus
# ============================================================
# 11. 获取离焦后 PSF（厚度仍为10mm时）
# ============================================================
PSF_analysis.ApplyAndWaitForCompletion()
PSF_results = PSF_analysis.GetResults()
PSF_data = PSF_results.GetDataGrid(0)
psf_nx, psf_ny = PSF_data.Nx, PSF_data.Ny  # PSF 尺寸可能不同（512x512）
PSF_matrix_zemax = np.array(list(PSF_data.Values), dtype=float)
PSF_matrix_zemax = PSF_matrix_zemax.reshape(psf_ny, psf_nx)  # ✅ reshape
# 对应 MATLAB: flip(flip(PSF_matrix_zemax, 1), 2)
# MATLAB axis 1 = 行(上下翻转), axis 2 = 列(左右翻转)
PSF_matrix_de = np.flip(np.flip(PSF_matrix_zemax, axis=0), axis=1)
print(f"PSF 矩阵尺寸: {PSF_matrix_de.shape}")
# ============================================================
# 12. 绘制离焦前后波前图（对应 MATLAB subplot(1,3,x)）
# ============================================================
# fig, axes = plt.subplots(1, 3, figsize=(15, 4))
#
# im0 = axes[0].imshow(wavefront_matrix_focus, origin='lower', aspect='auto')
# plt.colorbar(im0, ax=axes[0])
# axes[0].set_title("镜面随机移动后的波前图")
#
# im1 = axes[1].imshow(wavefront_matrix_de, origin='lower', aspect='auto')
# plt.colorbar(im1, ax=axes[1])
# axes[1].set_title("主镜离焦后的波前图")
#
# im2 = axes[2].imshow(wavefront_matrix_deta, origin='lower', aspect='auto')
# plt.colorbar(im2, ax=axes[2])
# axes[2].set_title("焦平面离焦10mm引入的波前变化")
# plt.tight_layout()
# plt.savefig("wavefront_comparison.png", dpi=150)
# plt.show()
# print("波前图已保存为 wavefront_comparison.png")
# # ============================================================
# # 13. 恢复原始厚度
# # ============================================================
scGroup.Thickness = temp_focus
print(f"已恢复原始厚度: {temp_focus} mm")

# ============================================================
# 1. 物理参数
# ============================================================
a       = 1e-4              # 归一化单位 (m)
N0      = 512               # 采样点数
d1      = 6.605 * a / N0    # 源平面采样间距 (m)
d2      = 8e-6 / a          # 像面采样间距 (m)
D1      = 6.605 * a         # 系统孔径 (m)
D2      = 512 * d2          # 接收面尺寸 (m)
wvl     = 2e-6              # 波长 (m)
Dz      = 132.812           # 传播距离/焦距 (m)
defocus = 0.100             # 离焦距离 (m)
Dz_de   = Dz + defocus

# 零填充最小点数估算
Nmin   = D1 * wvl * Dz / (d1 * (wvl * Dz - D2 * d1))
N_need = int(2 ** np.ceil(np.log2(Nmin)))
print(f"最小所需点数 Nmin={Nmin:.1f}，建议 N_need={N_need}")

zeros_padding = 1
N_Fresnel     = zeros_padding * N0

# ============================================================
# 2. 构建复振幅波前
#    wavefront_matrix_focus 需提前由 Zemax 赋值，单位：波长λ
# ============================================================
# wavefront_matrix_focus = ...  # (512, 512) ndarray

wavefront_phase    = np.exp(1j * 2 * np.pi * wavefront_matrix_focus)
wavefront_attitude = (wavefront_matrix_focus != 0).astype(float)
wavefront_complex  = wavefront_attitude * wavefront_phase

wavefront_complex_zp = zero_padding_complex(wavefront_complex, zeros_padding)

# 坐标向量（mm，用于绘图）
coords_wf = (np.arange(-(N_Fresnel // 2 - 1), N_Fresnel // 2 + 1)) * d1 * 1e3

# ============================================================
# 3. 绘制波前振幅与相位
# ============================================================
# fig, axes = plt.subplots(1, 2, figsize=(12, 5))
# ext = [coords_wf[0], coords_wf[-1], coords_wf[0], coords_wf[-1]]
#
# im0 = axes[0].imshow(np.abs(wavefront_complex_zp),
#                      extent=ext, origin='lower', aspect='equal')
# plt.colorbar(im0, ax=axes[0])
# axes[0].set(title="用于菲涅尔衍射波前图振幅",
#             xlabel="x / mm", ylabel="y / mm")
#
# im1 = axes[1].imshow(np.angle(wavefront_complex_zp),
#                      extent=ext, origin='lower', aspect='equal', cmap='RdBu')
# plt.colorbar(im1, ax=axes[1])
# axes[1].set(title="用于菲涅尔衍射波前图相位",
#             xlabel="x / mm", ylabel="y / mm")
#
# plt.tight_layout()
# plt.savefig("wavefront_input.png", dpi=150)
# plt.show()

# ============================================================
# 4. 菲涅尔传播有效性检查 & 传播计算
# ============================================================
d1_max = wvl * Dz / D1
hex_7comband_psf = None
x_figure = y_figure = None

if d1 > d1_max:
    print("⚠️  菲涅尔传播距离小于最小传播距离，会发生混叠现象！")
else:
    print("✅ 菲涅尔传播不会发生混叠现象")
    check_aliasing_condition(wavefront_complex_zp, wvl, d1, d2, Dz)

    x_psf, y_psf, hex_7comband_psf = two_step_prop(
        wavefront_complex_zp, wvl, d1, d2, Dz)

    # x_psf 为归一化坐标，乘以 a 还原为物理单位 (m)
    x_figure = x_psf * a
    y_figure = y_psf * a

    I = np.abs(hex_7comband_psf) ** 2
    I_normalized = (I - I.min()) / (I.max() - I.min())

    # ---- 提取目标区域（4096 µm 宽） ----
    half_width_m = 4096e-6 / 2.0
    dx = float(x_figure[1] - x_figure[0])
    num_points = int(round(half_width_m * 2 / dx))

    center_idx = N_Fresnel // 2
    start_idx  = max(0, center_idx - num_points // 2)
    end_idx    = min(N_Fresnel, start_idx + num_points)
    num_points = end_idx - start_idx

    PSF_sub = I_normalized[start_idx:end_idx, start_idx:end_idx]
    print(f"提取的区域宽度: {(num_points - 1) * dx * 1e6:.2f} µm")

    x_sub_mm = x_figure[start_idx:end_idx] * 1e3
    y_sub_mm = y_figure[start_idx:end_idx] * 1e3

    # fig, ax = plt.subplots(figsize=(6, 5))


# ============================================================
# 5. Zemax 导出 PSF 并绘图
# ============================================================
PSF_analysis.ApplyAndWaitForCompletion()
PSF_results = PSF_analysis.GetResults()
PSF_data    = PSF_results.GetDataGrid(0)

psf_nx, psf_ny = PSF_data.Nx, PSF_data.Ny
PSF_matrix_zemax = np.array(list(PSF_data.Values), dtype=float).reshape(psf_ny, psf_nx)
PSF_matrix = np.flip(np.flip(PSF_matrix_zemax, axis=0),axis=1) # 等效 MATLAB flip×2

N_zemax        = 512
image_delta_mm = PSF_settings.ImageDelta * 1e-3           # µm → mm
PSF_coords_mm  = np.arange(-N_zemax // 2, N_zemax // 2) * image_delta_mm

# fig, ax = plt.subplots(1,3,figsize=(18, 5))
#
# im1 = ax[0].imshow(PSF_matrix,
#                extent=[PSF_coords_mm[0], PSF_coords_mm[-1],
#                         PSF_coords_mm[0], PSF_coords_mm[-1]],
#                origin='lower', aspect='equal')
# plt.colorbar(im1, ax=ax[0])
# ax[0].set(title="Zemax 的 PSF 图像", xlabel="x / mm", ylabel="y / mm")
#
# im2 = ax[1].imshow(PSF_sub,
#                extent=[x_sub_mm[0], x_sub_mm[-1],
#                         y_sub_mm[0], y_sub_mm[-1]],
#                origin='lower', aspect='equal')
# plt.colorbar(im2, ax=ax[1])
# ax[1].set(title="Python 根据衍射公式得到的 PSF 图像", xlabel="x / mm", ylabel="y / mm")
#
# im3 = ax[2].imshow(PSF_matrix-PSF_sub,
#                extent=[x_sub_mm[0], x_sub_mm[-1],
#                         y_sub_mm[0], y_sub_mm[-1]],
#                origin='lower', aspect='equal')
# plt.colorbar(im3, ax=ax[2])
# ax[2].set(title="PSF图像差值", xlabel="x / mm", ylabel="y / mm")
#
# plt.tight_layout()
# plt.savefig("psf_zemax_and_python.png", dpi=150)
# plt.show()

# ============================================================
# 6. 利用 Zemax PSF 反演波前（逆向两步传播）
# ============================================================
if hex_7comband_psf is not None:
    back_input = np.sqrt(PSF_matrix) * np.exp(1j * np.angle(hex_7comband_psf))
    _, _, new_hex_psf = two_step_prop(back_input, wvl, d2, d1, -Dz)

    new_amplitude = np.abs(new_hex_psf)

    # # 图1：幅度与相位
    # fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # im0 = axes[0].imshow(new_amplitude / new_amplitude.max(),
    #                       origin='lower', aspect='equal')
    # plt.colorbar(im0, ax=axes[0])
    # axes[0].set_title("Zemax 图像恢复出的幅度")
    #
    # im1 = axes[1].imshow(np.angle(new_hex_psf),
    #                       origin='lower', aspect='equal', cmap='RdBu')
    # plt.colorbar(im1, ax=axes[1])
    # axes[1].set_title("Zemax 图像恢复出的相位")
    #
    # plt.tight_layout()
    # plt.savefig("recovered_wavefront.png", dpi=150)
    # plt.show()
    #
    # # 图2：恢复相位 vs 设定相位 vs 差值
    # fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    #
    # im0 = axes[0].imshow(np.angle(new_hex_psf),
    #                       origin='lower', aspect='equal', cmap='RdBu')
    # plt.colorbar(im0, ax=axes[0])
    # axes[0].set_title("Zemax 图像恢复出的相位")
    #
    # im1 = axes[1].imshow(np.angle(wavefront_complex_zp),
    #                       origin='lower', aspect='equal', cmap='RdBu')
    # plt.colorbar(im1, ax=axes[1])
    # axes[1].set_title("设定的波前相位")
    #
    # diff_phase = np.angle(wavefront_complex_zp) - np.angle(new_hex_psf)
    # im2 = axes[2].imshow(diff_phase,
    #                       origin='lower', aspect='equal', cmap='RdBu')
    # plt.colorbar(im2, ax=axes[2])
    # axes[2].set_title("差值（设定 − 恢复）")
    #
    # plt.tight_layout()
    # plt.savefig("phase_comparison.png", dpi=150)
    # plt.show()
# ============================================================
# 相位差算法
# ============================================================
# 导入zernike基底
# ============================================================
data = sio.loadmat(r'C:\Users\25313\Documents\Zemax\ZOS-API Projects\MATLABStandaloneApplication7\UDA_all.mat', squeeze_me=True, struct_as_record=False)

mask1_raw = data['mask1']
F0_raw    = data['F0']
Z_UDA_raw = data['Z_UDA']

n_total = mask1_raw.shape[0]  # 19，但最后一个是空的

# ============================================================
# 过滤掉空元素，只保留有效的18个子镜
# ============================================================
valid_idx = [i for i in range(n_total) if F0_raw[i].size > 0]
n_segments = len(valid_idx)
# mask1：19个有效子镜掩码
masks_list = [mask1_raw[i].astype(bool) for i in valid_idx]
# F0：(19, 37) 系数矩阵
F0_list   = [F0_raw[i].astype(float).ravel() for i in valid_idx]
F0_matrix = np.vstack(F0_list)
# Z_UDA：19个子镜 × 37个基底
Z_UDA_list = []
for i in valid_idx:
    Z_UDA_list.append([Z_UDA_raw[i][j].astype(float) for j in range(37)])
# 工具函数
# ============================================================
def torch_fft2(x):
    return torch.fft.fft2(x)
def torch_ifft2(x):
    return torch.fft.ifft2(x)
# ============================================================
# 正向模型：系数 → 瞳函数 → OTF
# ============================================================
def build_wavefront_segmented(c_flat, Z_UDA_list, n_segments, n_zernike, N, device,zernike_start=0):
    """
    c_flat : (n_segments * n_zernike,) tensor
    返回全孔径波前相位 (N, N)
    """
    c_matrix = c_flat.reshape(n_segments, n_zernike)  # (19, 37)
    phase = torch.zeros(N, N, dtype=torch.float32, device=device)

    for i in range(n_segments):
        for j in range(n_zernike):
            basis_ij = torch.tensor(
                Z_UDA_list[i][j+zernike_start].astype(np.float32), device=device)
            phase = phase + c_matrix[i, j] * basis_ij
    return phase

def build_pupil_and_otf_segmented(c_flat, Z_UDA_list, pupil_mask,wavefront_delta, n_segments, n_zernike, N, device, wvl, d1, d2, Dz):
    """
    c              : (nZernike,) tensor，待优化Zernike系数
    zernike_basis  : (N, N, nZernike) tensor，Zernike基底
    pupil_mask     : (N, N) tensor，瞳函数掩码
    wavefront_delta: (N, N) tensor，已知离焦相位（单位：rad）
    """
    # 波前相位 = Zernike基底
    phase = build_wavefront_segmented(
        c_flat, Z_UDA_list, n_segments, n_zernike, N, device)

    # 加上已知离焦相位
    phi = phase + wavefront_delta  # (N, N)

    # 瞳函数 H = mask * exp(i*phi)
    H = pupil_mask * torch.exp(1j * 2* np.pi *phi)  # (N, N) complex

    # PSF = |ifft2(H)|²
    U_out = two_step_prop_torch(H, wvl, d1, d2, Dz, device)
    psf = torch.abs(U_out) ** 2  # (N, N)
    psf = psf / psf.max()  #max归一化到1

    # OTF = fft2(PSF)
    S = torch_fft2(psf)  # (N, N) complex

    return S, H
# ============================================================
# 损失函数（对应 MATLAB zernretrieve_loop 的 J）
# ============================================================
def cost_function_segmented(c_flat, Z_UDA_list, pupil_mask,
                             imgDs, wavefront_deltas,
                             gamma, alpha, Rc,
                             n_segments, n_zernike, N, device, wvl, d1, d2, Dz):
    """
    c_flat          : 每个子镜的zernike系数
    Z_UDA_list      : (n_segments * n_zernike,) tensor
    imgDs           : (N, N, K) complex tensor，K张图像的FFT
    wavefront_deltas: (N, N, K) tensor，K张图像对应的已知相位（第0张为0）
    gamma           : 图像正则化参数
    Rc              : (nZernike, nZernike) 相位正则化矩阵
    """
    K = imgDs.shape[2]
    Sks = []
    for k in range(K):
        S_k, _ = build_pupil_and_otf_segmented(
            c_flat, Z_UDA_list, pupil_mask,
            wavefront_deltas[:, :, k],
            n_segments, n_zernike, N, device, wvl, d1, d2, Dz)
        Sks.append(S_k)

    Sks = torch.stack(Sks, dim=2)  # (N, N, K)

    # Q = Σ_k |Sk|² + γ
    Q = torch.sum(torch.abs(Sks) ** 2, dim=2) + gamma  # (N, N)

    # 分子项：|Σ_k conj(Dk) · Sk|²
    numer = torch.sum(torch.conj(imgDs) * Sks, dim=2)  # (N, N) complex

    # 图像项
    imgDs_sq = torch.sum(torch.abs(imgDs) ** 2, dim=2)  # (N, N)
    J_img = torch.sum(imgDs_sq - torch.abs(numer) ** 2 / Q)

    # 相位正则项（通常 alpha=0 可忽略）
    J_phase = alpha * (c_flat @ Rc @ c_flat)

    J = J_img.real + J_phase
    return J
# ============================================================
# 主优化循环
# ============================================================
def phase_diversity_pytorch(PSF_focus, PSF_defocus,
                             F0_matrix,
                             Z_UDA_list, masks_list,
                             defocus_phase_rad,
                             n_segments=19, n_zernike=37,
                             gamma=1e-6, alpha=0.0,
                             lr=1e-3, n_iter=300,
                             device='cpu'):
    """
    PSF_focus       : (N, N) ndarray，焦面PSF
    PSF_defocus     : (N, N) ndarray，离焦面PSF
    Z_UDA_list      : List[18][37] of (N,N) ndarray，Zernike基底
    masks_list      : List[18] of (N,N) bool ndarray
    defocus_phase_rad: (N, N) ndarray，离焦引入的相位（单位：rad）
    """
    N = PSF_focus.shape[0]
    device = torch.device(device)

    # ---- 准备观测量（FFT） ----
    img_focus   = torch.tensor(PSF_focus,   dtype=torch.float32, device=device)
    img_defocus = torch.tensor(PSF_defocus, dtype=torch.float32, device=device)
    # 归一化观测图像，避免损失函数数量级过大
    img_focus = img_focus / img_focus.max()  #max归一化
    img_defocus = img_defocus / img_defocus.max()  #max归一化

    # 堆叠成 (N, N, 2)，第0张焦面，第1张离焦面
    imgs = torch.stack([img_focus, img_defocus], dim=2).to(torch.complex64)
    imgDs = torch_fft2(imgs.permute(2, 0, 1)).permute(1, 2, 0)  # (N, N, 2)

    # ---- 瞳函数掩码 ----
    full_mask_np = np.zeros((N, N), dtype=np.float32)
    for m in masks_list:
        full_mask_np += m.astype(np.float32)
    full_mask_np = np.clip(full_mask_np, 0, 1)
    pupil_mask = torch.tensor(full_mask_np, device=device)

    # ---- 已知相位 ----
    delta_np = np.zeros((N, N, 2), dtype=np.float32)
    delta_np[:, :, 1] = defocus_phase_rad.astype(np.float32)  # 第1张为离焦
    wavefront_deltas = torch.tensor(delta_np, device=device)

    # ---- 正则化矩阵 Rc（简化为单位矩阵） ----
    Rc = torch.eye(n_segments * n_zernike, device=device)

    # ---- 待优化参数 ----
    noise_level = 0.5  # 扰动幅度，单位波长
    c_init = F0_matrix.ravel()
    # c_init = F0_matrix.ravel() + np.random.randn(n_segments * n_zernike) * noise_level
    c = torch.tensor(
        c_init.astype(np.float32),
        device=device
    ).requires_grad_(True)
    # c = (torch.rand(n_segments * n_zernike, dtype=torch.float32, device=device) * 2 - 1) * 5
    # c = c.requires_grad_(True)

    # ============================================================
    # 敏感度验证：损失函数是否在F0附近有最小值
    # 沿第一个子镜的第一个Zernike系数方向做1D扫描
    # ============================================================
    scan_range = np.linspace(-3, 3, 61)
    n_zernike_scan = n_zernike

    c_base = torch.tensor(
        F0_matrix[:, :n_zernike_scan].ravel().astype(np.float32), device=device)

    fig, axes = plt.subplots(1, n_zernike_scan, figsize=(5 * n_zernike_scan, 5))

    seg_idx = 0  # 只扫描第0个子镜

    for coeff_idx in range(n_zernike_scan):
        flat_idx = seg_idx * n_zernike_scan + coeff_idx  # 在c_base中的位置
        true_val = F0_matrix[seg_idx, coeff_idx]

        J_scan = []
        with torch.no_grad():
            for delta in scan_range:
                c_test = c_base.clone()
                c_test[flat_idx] = torch.tensor(true_val + delta)
                J_val = cost_function_segmented(
                    c_test, Z_UDA_list, pupil_mask,
                    imgDs, wavefront_deltas,
                    gamma, alpha, Rc,
                    n_segments, n_zernike_scan, N, device, wvl, d1, d2, Dz)
                J_scan.append(J_val.item())

        J_scan = np.array(J_scan)
        min_idx = np.argmin(J_scan)
        min_val = true_val + scan_range[min_idx]

        axes[coeff_idx].plot(scan_range + true_val, J_scan)
        axes[coeff_idx].axvline(x=true_val, color='r', linestyle='--',
                                label=f'F0={true_val:.3f}')
        axes[coeff_idx].axvline(x=min_val, color='g', linestyle='--',
                                label=f'最小值={min_val:.3f}')
        axes[coeff_idx].set_xlabel(f"第{coeff_idx}项系数值")
        axes[coeff_idx].set_ylabel("J")
        axes[coeff_idx].set_title(f"子镜{seg_idx} Zernike第{coeff_idx}项敏感度")
        axes[coeff_idx].legend(fontsize=8)
        print(f"子镜{seg_idx} 第{coeff_idx}项: F0={true_val:.4f}, 损失最小值={min_val:.4f}")

    plt.tight_layout()
    plt.savefig("sensitivity_scan_seg0.png", dpi=150)
    plt.show()

    optimizer = torch.optim.Adam([c], lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20)
    # ---- 优化循环 ----
    J_history = []
    print("开始 Phase Diversity 优化（PyTorch 自动微分）...")

    for it in range(n_iter):
        optimizer.zero_grad()

        J = cost_function_segmented(
            c, Z_UDA_list, pupil_mask,
            imgDs, wavefront_deltas,
            gamma, alpha, Rc,
            n_segments, n_zernike, N, device, wvl, d1, d2, Dz)

        J.backward()
        optimizer.step()
        scheduler.step(J.item())   # ReduceLROnPlateau 需要传入当前loss

        J_val = J.item()
        J_history.append(J_val)

        if it % 20 == 0:
            print(f"  iter={it:4d}  J={J_val:.6e}")

    print(f"优化完成，最终 J={J_history[-1]:.6e}")

    # ---- 提取结果 ----
    c_result = c.detach().cpu().numpy().reshape(n_segments, n_zernike)  # (18, 37)
    # ---- 重建波前 ----
    wavefront_recovered = np.zeros((N, N))
    for i in range(n_segments):
        for j in range(n_zernike):
            wavefront_recovered += c_result[i, j] * Z_UDA_list[i][j]

    return c_result, wavefront_recovered, J_history
# ============================================================
# 调用入口
# ============================================================
# 构建离焦相位（单位：rad）
coords = (np.arange(-N0 // 2, N0 // 2)) * d1
X, Y = np.meshgrid(coords, coords)
full_mask_np = np.zeros((N0, N0))
for m in masks_list:
    full_mask_np += m.astype(float)
defocus_phase_lambda = wavefront_matrix_deta

c_result, wavefront_recovered, J_history = phase_diversity_pytorch(
    PSF_matrix.copy(),
    PSF_matrix_de.copy(),
    F0_matrix[:,:6],
    Z_UDA_list,
    masks_list,
    defocus_phase_lambda,
    n_segments=19,
    n_zernike=6,
    gamma=1e-6,
    alpha=0.0,
    lr=1e-3,
    n_iter=100,
)

# ---- 可视化 ----
# 构建全孔径掩码
full_mask_np = np.zeros((N0, N0))
for m in masks_list:
    full_mask_np += m.astype(float)
full_mask_np = np.clip(full_mask_np, 0, 1)

# 掩盖孔径外（用 nan）
def apply_mask(arr, mask):
    return np.where(mask > 0, arr, np.nan)

# 恢复波前（单位：波长）
wf_recovered     = apply_mask(wavefront_recovered, full_mask_np)
# Zemax 真实初始波前（单位：波长）
wf_focus_true    = apply_mask(wavefront_matrix_focus, full_mask_np)
# 两者差值
wf_diff          = apply_mask(wavefront_recovered - wavefront_matrix_focus, full_mask_np)

fig = plt.figure(figsize=(18, 10))

# ---- 第一行：波前对比 ----
ax1 = fig.add_subplot(2, 3, 1)
im1 = ax1.imshow(wf_focus_true, origin='lower', cmap='RdBu')
plt.colorbar(im1, ax=ax1, label='波长 λ')
ax1.set_title("Zemax 真实波前（焦面）")

ax2 = fig.add_subplot(2, 3, 2)
im2 = ax2.imshow(wf_recovered, origin='lower', cmap='RdBu')
plt.colorbar(im2, ax=ax2, label='波长 λ')
ax2.set_title("相位差算法恢复波前")

ax3 = fig.add_subplot(2, 3, 3)
im3 = ax3.imshow(wf_diff, origin='lower', cmap='RdBu')
plt.colorbar(im3, ax=ax3, label='波长 λ')
ax3.set_title("差值（恢复 − 真实）")

# ---- 第二行：损失曲线 + Zernike系数对比 ----
ax4 = fig.add_subplot(2, 3, 4)
ax4.plot(J_history)
ax4.set_title("损失函数收敛曲线")
ax4.set_xlabel("迭代次数")
ax4.set_ylabel("J")
ax4.set_yscale('log')

n_zernike=6
F0_matrix=F0_matrix[:,4:4+n_zernike]
ax5 = fig.add_subplot(2, 3, 5)
# 每个子镜的恢复系数 vs 真实系数（F0_matrix）
for i in range(n_segments):
    ax5.plot(c_result[i], alpha=0.5, linewidth=0.8)
ax5.set_title("恢复的 Zernike 系数（各子镜）")
ax5.set_xlabel("Zernike 项")
ax5.set_ylabel("系数值（波长）")

ax6 = fig.add_subplot(2, 3, 6)
for i in range(n_segments):
    ax6.plot(F0_matrix[i], alpha=0.5, linewidth=0.8)
ax6.set_title("真实 Zernike 系数 F0（各子镜）")
ax6.set_xlabel("Zernike 项")
ax6.set_ylabel("系数值（波长）")

plt.tight_layout()
plt.savefig("phase_diversity_result.png", dpi=150)
plt.show()

# ---- 额外：逐子镜系数误差 ----
coeff_error = c_result - F0_matrix   # (18, 37)
rms_per_seg = np.sqrt(np.mean(coeff_error ** 2, axis=1))

print("\n各子镜 Zernike 系数 RMS 误差：")
for i in range(n_segments):
    print(f"  子镜 {i:2d}: RMS={rms_per_seg[i]:.6f} λ")
print(f"全局 RMS 误差: {np.sqrt(np.mean(coeff_error**2)):.6f} λ")

fig, axes = plt.subplots(3, 6, figsize=(20, 10))
axes = axes.ravel()

for i in range(n_segments):
    axes[i].plot(F0_matrix[i], label='真实F0', linewidth=2, color='blue')
    axes[i].plot(c_result[i],  label='恢复值', linewidth=1.5,
                 color='red', linestyle='--')
    axes[i].set_title(f"子镜 {i}")
    axes[i].set_xlim(0, 36)
    if i == 0:
        axes[i].legend(fontsize=8)

for i in range(n_segments, len(axes)):
    axes[i].axis('off')

plt.suptitle("各子镜 Zernike 系数：真实值 vs 恢复值")
plt.tight_layout()
plt.savefig("coeff_comparison.png", dpi=150)
plt.show()

# 打印全局误差
coeff_error = c_result - F0_matrix
noise_level = 0.5  # 扰动幅度，单位波长
c_init = F0_matrix.ravel() + np.random.randn(n_segments * n_zernike) * noise_level
print(f"\n全局 RMS 误差: {np.sqrt(np.mean(coeff_error**2)):.6f} λ")
print(f"初始随机值 RMS: {np.sqrt(np.mean((c_init.reshape(n_segments,n_zernike) - F0_matrix)**2)):.6f} λ")
print(f"误差是否减小: {np.sqrt(np.mean(coeff_error**2)) < np.sqrt(np.mean((c_init.reshape(n_segments,n_zernike) - F0_matrix)**2))}")