import scipy.io as sio
data = sio.loadmat(r'C:\Users\25313\Documents\Zemax\ZOS-API Projects\MATLABStandaloneApplication7\UDA_all.mat', squeeze_me=True, struct_as_record=False)

# # 先打印顶层结构
# print("顶层变量:", [k for k in data.keys() if not k.startswith('__')])
#
# mask1_raw = data['mask1']
# F0_raw    = data['F0']
# Z_UDA_raw = data['Z_UDA']
#
# print("mask1 shape:", mask1_raw.shape)
# print("mask1 dtype:", mask1_raw.dtype)        # 这里会显示字段名，如 [('seg1', ...), ('seg2', ...)]
# print("mask1 dtype.names:", mask1_raw.dtype.names)
#
# print("\nF0 shape:", F0_raw.shape)
# print("F0 dtype.names:", F0_raw.dtype.names)
# # 看每个元素的类型和结构
# print("=== mask1[0] ===")
# elem = mask1_raw[0]
# print(type(elem))
# print(elem.shape if hasattr(elem, 'shape') else "no shape")
# print(elem.dtype if hasattr(elem, 'dtype') else "no dtype")
# print(repr(elem) if elem.size < 10 else f"array, shape={elem.shape}")
#
# print("\n=== F0[0] ===")
# elem = F0_raw[0]
# print(type(elem))
# print(elem.shape if hasattr(elem, 'shape') else "no shape")
# print(repr(elem) if hasattr(elem,'size') and elem.size < 50 else f"array, shape={elem.shape}")
#
# print("\n=== Z_UDA[0] ===")
# elem = Z_UDA_raw[0]
# print(type(elem))
# print(elem.shape if hasattr(elem, 'shape') else "no shape")
# print(elem.dtype if hasattr(elem, 'dtype') else "no dtype")
# print(elem.dtype.names if hasattr(elem,'dtype') else "no names")
#
# print("\n=== Z_UDA[0][0] ===")  # 再往里一层
# inner = Z_UDA_raw[0]
# try:
#     elem2 = inner[0]
#     print(type(elem2))
#     print(elem2.shape if hasattr(elem2, 'shape') else "no shape")
#     print(elem2.dtype.names if hasattr(elem2,'dtype') else "no names")
# except Exception as e:
#     print("报错:", e)
#
# print("\nZ_UDA shape:", Z_UDA_raw.shape)
# print("Z_UDA dtype.names:", Z_UDA_raw.dtype.names)
#
# # 取第一个字段看内部结构
# first_mask_field = mask1_raw.dtype.names[0]
# print(f"\nmask1['{first_mask_field}'] type:", type(mask1_raw[first_mask_field]))
# print(f"mask1['{first_mask_field}'] shape:", mask1_raw[first_mask_field].shape)
#
# first_F0_field = F0_raw.dtype.names[0]
# print(f"\nF0['{first_F0_field}'] shape:", F0_raw[first_F0_field].shape)
#
# first_Z_field = Z_UDA_raw.dtype.names[0]
# inner = Z_UDA_raw[first_Z_field]
# print(f"\nZ_UDA['{first_Z_field}'] type:", type(inner))
# print(f"Z_UDA['{first_Z_field}'] shape:", inner.shape)
# print(f"Z_UDA['{first_Z_field}'] dtype.names:", inner.dtype.names)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
im0 = axes[0].imshow(pupil_mask,
                      origin='lower', aspect='equal')
plt.colorbar(im0, ax=axes[0])
wavefront_deltas[:,:,1]=wavefront_deltas[:,:,1]/wavefront_deltas[:,:,1].max()
im1 = axes[1].imshow(wavefront_deltas[:,:,1].cpu().numpy(),
                      origin='lower', aspect='equal')
plt.colorbar(im1, ax=axes[1])
plt.tight_layout()
plt.show()

phase_np = phase.detach().cpu().numpy()
fig, axes = plt.subplots(figsize=(6, 5))
im0 = axes.imshow(phase_np, origin='lower', aspect='equal')
plt.colorbar(im0, ax=axes)
plt.show()