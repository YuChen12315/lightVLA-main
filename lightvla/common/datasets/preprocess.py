from typing import Dict, List, Tuple, Callable, Optional, Any
import random
import numpy as np
from PIL import Image
import torch
from transformers import PreTrainedTokenizerBase
# from transforms3d.euler import mat2euler, euler2mat
import open3d as o3d
from datetime import datetime
import os
import torch_scatter
import transforms3d
from concerto.transform import Compose as ConcertoCompose
from typing import Optional, Union


class ImageTransform:
    def __call__(
        self, img: Image, **kwargs: str
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]: ...


def get_k(values: list, k: int) -> list:
    if len(values) < k:
        values = list(values) + [values[-1]] * (k - len(values))
    else:
        values = values[:k]
    return values


def make_SE3(position_xyz, quat, quat_format):
    q = np.array(quat, dtype=np.float64).copy()
    if quat_format == "xyzw":
        q = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)  # [w,x,y,z]
    elif quat_format == "wxyz":
        pass
    else:
        raise ValueError("quat_format must be 'xyzw' or 'wxyz'")
    q = q / (np.linalg.norm(q) + 1e-12)
    R = transforms3d.quaternions.quat2mat(q)
    T = np.eye(4, dtype=np.float64)
    T[:3,:3] = R
    T[:3, 3] = np.asarray(position_xyz, dtype=np.float64)
    return T

def build_robot_T_image(
    cam_extrinsics: Dict[str, Any], robot_base_extrinsics: Optional[Dict[str, Any]] = None,
    quat_format_cam: str = "wxyz", quat_format_robot: str = "xyzw",
    T_cam_correction: Optional[np.ndarray] = None):
    if T_cam_correction is None:
        T_cam_correction = np.array([[0,0,1,0], [-1,0,0,0], [0,-1,0,0], [0,0,0,1]], dtype=np.float64)
    T_cam = make_SE3(cam_extrinsics["position"], cam_extrinsics["orientation"], quat_format_cam)
    if robot_base_extrinsics is not None:
        T_world_robot = make_SE3(robot_base_extrinsics["position"], robot_base_extrinsics["orientation"], quat_format_robot)
        T_robot_world = np.linalg.inv(T_world_robot)
        T_robot_cam = T_robot_world @ T_cam
    else:
        T_robot_cam = T_cam
    T_robot_image = T_robot_cam @ T_cam_correction
    return T_robot_image, T_robot_cam

def camera_position_in_robot(cam_extrinsics: Dict[str, Any], robot_base_extrinsics: Optional[Dict[str, Any]] = None,
                             quat_format_cam: str = "wxyz", quat_format_robot: str = "xyzw"):
    _, T_robot_cam = build_robot_T_image(cam_extrinsics, robot_base_extrinsics,
                                         quat_format_cam=quat_format_cam, quat_format_robot=quat_format_robot)
    return T_robot_cam[:3, 3].copy()

def depth_rgb_to_point_cloud(depth_map: np.ndarray, rgb_image: np.ndarray, 
    intrinsics: Dict[str, Any], extrinsics: Dict[str, Any],
    cam_crop_cfg: Dict[str, Any], robot_base_extrinsics: Optional[Dict[str, Any]] = None, 
    quat_format_cam: str = "wxyz", quat_format_robot: str = "xyzw",
    T_cam_correction: np.ndarray = np.array([[0,0,1,0], [-1,0,0,0], [0,-1,0,0], [0,0,0,1]], dtype=np.float64),
    *, apply_extrinsics: bool = False, robot_crop_cfg: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, np.ndarray]:
    if depth_map.ndim == 3 and depth_map.shape[-1] == 1:
        depth_map = depth_map[..., 0]

    H, W = depth_map.shape
    fx, fy = intrinsics["fx"], intrinsics["fy"]
    cx, cy = intrinsics["cx"], intrinsics["cy"]
    v, u = np.mgrid[0:H, 0:W]
    z_cam = depth_map.astype(np.float32, copy=False)
    valid_mask_2d = np.isfinite(z_cam) & (z_cam > 0)

    if not np.any(valid_mask_2d):
        return np.zeros((0, 6), np.float32), np.zeros((0, 2), np.float32)
    u_valid = u[valid_mask_2d].astype(np.float32)
    v_valid = v[valid_mask_2d].astype(np.float32)
    z_valid = z_cam[valid_mask_2d]  # float32, shape (N,)
    colors_valid = rgb_image[valid_mask_2d]  # (N,3), uint8
    if not apply_extrinsics:
        x_cam = (u_valid - cx) * z_valid / fx
        y_cam = (v_valid - cy) * z_valid / fy
        y_min, y_max = cam_crop_cfg.get("y_range", (-1.0, 1.0))
        r_xz_max = cam_crop_cfg.get("radius_xz", 1.8)
        z_range = cam_crop_cfg.get("z_range", (0.05, 1.3))
        keep = (y_cam > y_min) & (y_cam < y_max)
        keep &= (np.sqrt(x_cam**2 + z_valid**2) < r_xz_max)

        if z_range is not None:
            z_min, z_max = z_range
            keep &= (z_valid > z_min) & (z_valid < z_max)

        if not np.any(keep):
            return np.zeros((0, 6), np.float32), np.zeros((0, 2), np.float32)

        u_valid = u_valid[keep]
        v_valid = v_valid[keep]
        z_valid = z_valid[keep]
        x_cam = x_cam[keep]
        y_cam = y_cam[keep]
        colors = colors_valid[keep]
        pts = np.stack((x_cam, y_cam, z_valid), axis=-1)  # (N',3)
    else:
        x_cam = (u_valid - cx) * z_valid / fx
        y_cam = (v_valid - cy) * z_valid / fy
        points_cam = np.stack((x_cam, y_cam, z_valid), axis=-1).astype(np.float64)
        colors = colors_valid
        ones = np.ones((points_cam.shape[0], 1), dtype=np.float64)
        points_h = np.hstack([points_cam, ones]).T  # (4,N)

        T_robot_img, _ = build_robot_T_image(
            extrinsics,
            robot_base_extrinsics,
            quat_format_cam=quat_format_cam,
            quat_format_robot=quat_format_robot,
            T_cam_correction=T_cam_correction,
        )
        pts_robot = (T_robot_img @ points_h)[:3].T
        pts = pts_robot.astype(np.float32)

        if robot_crop_cfg is None:
            robot_crop_cfg = {}
        Y_MIN, Y_MAX = robot_crop_cfg.get("y_range", (-1.0, 1.0))
        R_MAX = robot_crop_cfg.get("radius_xz", 1.8)

        mask_y = (pts[:, 1] > Y_MIN) & (pts[:, 1] < Y_MAX)
        mask_r = np.linalg.norm(pts[:, [0, 2]], axis=1) < R_MAX
        keep_robot = mask_y & mask_r
        if not np.any(keep_robot):
            return np.zeros((0, 6), np.float32), np.zeros((0, 2), np.float32)
        pts = pts[keep_robot]
        colors = colors[keep_robot]
        u_valid = u_valid[keep_robot]
        v_valid = v_valid[keep_robot]

    pc_rgb = np.hstack([pts.astype(np.float32), colors.astype(np.float32)])
    uv_coords_valid = np.stack([u_valid, v_valid], axis=-1).astype(np.float32)
    return pc_rgb, uv_coords_valid

def calculate_normals(points_xyz: np.ndarray, camera_position: np.ndarray = np.array([0,0,0])) -> np.ndarray:
    if points_xyz.shape[0] == 0:
        return np.zeros((0,3), np.float32)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_xyz)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30))
    pcd.orient_normals_towards_camera_location(camera_location=camera_position.astype(np.float64).reshape((3,1)))
    return np.asarray(pcd.normals).astype(np.float32)

def ensure_pc_ctx(pc_ctx: Optional[dict]) -> dict:
    if pc_ctx is None:
        pc_ctx = {}
    cam_info = pc_ctx.get("camera_info") or {}
    cam_info.setdefault("front_rand_small", {"position": [0.0, 0.0, 0.0], "orientation": [1.0, 0.0, 0.0, 0.0]})
    rbe = pc_ctx.get("robot_base_extrinsics", None)
    rbe = rbe if rbe is not None else {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
    return {"camera_info": cam_info, "robot_base_extrinsics": rbe}

def resize_with_bbox(  # rgb0 (448,448,3) depth0 (448,448,1)
    image: Image.Image,
    bbox: Optional[np.ndarray],
    target_size: Tuple[int, int],
    random_padding: bool = True,
) -> Tuple[Image.Image, Optional[np.ndarray]]:
    """
    Resize the image to target size. Pad if necessary.
    Also computes the bbox on the resized & padded image.
    """
    original_size = image.size
    ratio = min(target_size[0] / original_size[0], target_size[1] / original_size[1])
    new_size = (int(original_size[0] * ratio), int(original_size[1] * ratio))
    image = image.resize(new_size, Image.LANCZOS)

    new_image = Image.new("RGB", target_size)
    if random_padding:
        paste_x = random.randint(0, target_size[0] - new_size[0])
        paste_y = random.randint(0, target_size[1] - new_size[1])
    else:
        paste_x = (target_size[0] - new_size[0]) // 2
        paste_y = (target_size[1] - new_size[1]) // 2
    new_image.paste(image, (paste_x, paste_y))

    if bbox is not None:
        new_bbox = bbox * ratio
        new_bbox[0] += paste_x
        new_bbox[1] += paste_y
        new_bbox[2] += paste_x
        new_bbox[3] += paste_y
        new_bbox = np.array([int(t) for t in new_bbox])
    else:
        new_bbox = None

    return new_image, new_bbox

def to_open3d_pcd(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()
    if points.size == 0:
        return pcd
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
    return pcd

def create_custom_concerto_transform():
    config = [
        dict(type="CenterShift", apply_z=True),
        dict(type="GridSample", grid_size=0.01, hash_type="fnv",
             mode="train", return_grid_coord=True, return_inverse=True),
        dict(type="NormalizeColor"),
        dict(type="ToTensor"),
        dict(type="Collect", keys=("coord","grid_coord","color","inverse"),
             feat_keys=("coord","color")),
    ]
    return ConcertoCompose(config)

def save_point_cloud_as_ply(filename: str, points: np.ndarray, colors: np.ndarray):
    out_dir = os.path.dirname(filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        
    pcd = to_open3d_pcd(points, colors)
    ok = o3d.io.write_point_cloud(filename, pcd)
    if ok:
        print(f"Point cloud successfully saved to: {os.path.abspath(filename)}")
    else:
        cwd = os.getcwd()
        print(f"Failed to write: {filename}\n Current working directory: {cwd}\n Directory exists: {os.path.isdir(out_dir) if out_dir else True}")


class DataPreprocessor:
    image_transform: ImageTransform
    def __init__(self, image_size, image_transform):
        self.image_transform = image_transform
        self.image_size = image_size
        self.pc_transform = create_custom_concerto_transform() 
        self._saved_first_ply = False
        
    def transform_img_bbox(self, raw_images: Dict[str, np.ndarray], raw_bboxs: Optional[Dict[str, np.ndarray]]) -> Tuple[torch.Tensor, Optional[np.ndarray]]:

        img, bbox = resize_with_bbox(
            Image.fromarray(raw_images),
            raw_bboxs if raw_bboxs is not None else None,
            (self.image_size, self.image_size),
            # random_padding=random_padding,
        )
        pixel_value = self.image_transform(img)
        if bbox is not None:
            bbox = bbox / self.image_size * 2 - 1
            
        return pixel_value, bbox
    
    def build_transformed_pc_from_singleview(
        self, raw_images: Dict[str, np.ndarray],
        raw_depths: Dict[str, Optional[np.ndarray]], 
        pc_ctx: Optional[dict],
        vit_image_size: int, patch_size: int = 14,
    ) -> Optional[torch.Tensor]:
        use_extrinsics = False
        if not raw_depths:
            return None

        all_camera_info = {}
        robot_base_extrinsics = None
        if pc_ctx and use_extrinsics:
            all_camera_info = pc_ctx.get("camera_info", {}) or {}
            robot_base_extrinsics = pc_ctx.get("robot_base_extrinsics", None)

        all_pcs = []
        cam_pos_dict = {}

        depth_np = raw_depths.get("front", None)
        imgs = raw_images.get("front", None)
        img = np.array(imgs[0])
        
        # depth_np.shape (1, 256, 256, 1)
        depth_np = np.squeeze(depth_np, axis=0) if depth_np.shape[0] == 1 else depth_np
        depth_np = np.squeeze(depth_np, axis=-1)
        
        cam_info = all_camera_info.get(f"front_rand_small", None)
        H_orig, W_orig = img.shape[:2]
        # print(f"[build_transformed_pc_from_singleview] H_orig: {H_orig}, W_orig: {W_orig}", flush=True)
        intr = {
            'fx': 322.6666666666667 * (W_orig / 256.0), 'fy': 322.6666666666667 * (H_orig / 256.0),
            'cx': W_orig / 2.0, 'cy': H_orig / 2.0,
        }
        
        
        pc_with_rgb, uv_coords = depth_rgb_to_point_cloud(
            depth_map=depth_np, rgb_image=img,
            intrinsics=intr,
            extrinsics=({'position': [0,0,0], 'orientation': [1,0,0,0]} if not use_extrinsics
                        else {'position': cam_info['position'], 'orientation': cam_info['orientation']}),
            cam_crop_cfg={"y_range": (-1.0, 1.0), "radius_xz": 1.4, "z_range": (0.05, 1.4)},
            robot_base_extrinsics=(None if not use_extrinsics else robot_base_extrinsics),
            quat_format_cam="wxyz", quat_format_robot="xyzw",
            apply_extrinsics=False
        )
        
        if pc_with_rgb.shape[0] == 0:
            return None

        H_orig, W_orig = img.shape[0], img.shape[1]
        grid_w, grid_h = vit_image_size // patch_size, vit_image_size // patch_size
        u, v = uv_coords[:, 0], uv_coords[:, 1]
        u_vit = u * (vit_image_size / float(W_orig))
        v_vit = v * (vit_image_size / float(H_orig))
        pu = np.clip((u_vit // patch_size).astype(np.int64), 0, grid_w - 1)
        pv = np.clip((v_vit // patch_size).astype(np.int64), 0, grid_h - 1)
        patch_idx_np = (pv * grid_w + pu).astype(np.int64).reshape(-1, 1)

        cam_idx = 1
        cam_col = np.full((pc_with_rgb.shape[0], 1), cam_idx, dtype=np.int16)

        final_pc_with_cam_patch = np.hstack([
            pc_with_rgb, cam_col.astype(np.float32), patch_idx_np.astype(np.float32)
        ])  # (N, 11)
        all_pcs.append(final_pc_with_cam_patch)

        cam_pos = (np.array([0,0,0], dtype=np.float64) if not use_extrinsics else
                    camera_position_in_robot(
                        cam_extrinsics={'position': cam_info['position'], 'orientation': cam_info['orientation']},
                        robot_base_extrinsics=robot_base_extrinsics, quat_format_cam="wxyz", quat_format_robot="xyzw"
                    ))
        cam_pos_dict["front"] = cam_pos

        if not all_pcs:
            return None
        per_coords, per_colors, per_grids, per_cam_down, per_patch_down = [], [], [], [], []
        
        cam_idx = 1
        pcs_view = [pc for pc in all_pcs if pc.shape[1] >= 8 and int(pc[0, 6]) == cam_idx]
        combined_view = np.concatenate(pcs_view, axis=0)
        pcs_np = combined_view[:, :6]
        cam_id_np = combined_view[:, 6].astype(np.int64)
        patch_np = combined_view[:, 7].astype(np.int64)
        point_data = {"coord": pcs_np[:, :3].astype(np.float32), "color": pcs_np[:, 3:6].astype(np.float32)}
        td = self.pc_transform(point_data)  # per-view grid sampling
        coord_v, color_v = td["coord"], td["color"]
        grid_coord_v, inverse_idx_v = td["grid_coord"], td["inverse"].long()
        N_v = coord_v.shape[0]
        cam_t = torch.from_numpy(cam_id_np).to(torch.long)
        patch_t = torch.from_numpy(patch_np).to(torch.long)
        cam_down_v = torch_scatter.scatter_mean(cam_t.to(torch.float32), inverse_idx_v, dim=0, dim_size=N_v).round().clamp(min=0).unsqueeze(-1)
        patch_down_v = torch_scatter.scatter_mean(patch_t.to(torch.float32), inverse_idx_v, dim=0, dim_size=N_v).round().clamp(min=0).unsqueeze(-1)
        
        per_coords.append(coord_v); per_colors.append(color_v); per_grids.append(grid_coord_v)
        per_cam_down.append(cam_down_v); per_patch_down.append(patch_down_v)
        if not per_coords:
            return None
        coord = torch.cat(per_coords, dim=0)
        color = torch.cat(per_colors, dim=0)
        grid_coord = torch.cat(per_grids, dim=0)
        cam_down = torch.cat(per_cam_down, dim=0)
        patch_down = torch.cat(per_patch_down, dim=0)
        
        if coord.shape[0] == 0:
            return None

        coord_np = coord.detach().cpu().numpy()
        normals_np = np.zeros_like(coord_np, dtype=np.float32)

        mask_front = (cam_down.squeeze(-1) == 1).cpu().numpy()
        cam_pos_front = cam_pos_dict.get("front", np.array([0,0,0], dtype=np.float64))
        if mask_front.any():
            normals_np[mask_front] = calculate_normals(coord_np[mask_front], camera_position=cam_pos_front)
        normal = torch.from_numpy(normals_np).to(coord.dtype).to(coord.device)

        transformed_pc = torch.cat([coord, color, normal, grid_coord, cam_down, patch_down], dim=-1)
        return transformed_pc

    def transform(self, raw_data):

        pixel_values, bbox = self.transform_img_bbox(raw_data["images"], raw_data.bboxs)
        depths_tensor = None
        transformed_pc = None
        
        view_depth = raw_data["depth"]
        if isinstance(view_depth, list):
            view_depth = np.array(view_depth)

        temp_tensor = torch.from_numpy(view_depth)
        if temp_tensor.dim() == 5:
            processed_tensor = temp_tensor.squeeze(0).permute(0, 3, 1, 2).float()
        elif temp_tensor.dim() == 4:
            processed_tensor = temp_tensor.permute(0, 3, 1, 2).float()
        else:
            raise ValueError(f"error")

        depths_tensor = processed_tensor.unsqueeze(0)

        pc_ctx_raw = getattr(raw_data, "pc_ctx", None)
        pc_ctx = ensure_pc_ctx(pc_ctx_raw)
        try:
            transformed_pc = self.build_transformed_pc_from_singleview(
                raw_images=raw_data["images"],
                raw_depths={k: (v[0] if isinstance(v, list) else v) for k,v in raw_data.depths.items()},
                pc_ctx=pc_ctx,
                vit_image_size=self.image_size,
            )
            
        except Exception:
            transformed_pc = torch.zeros((0, 14), dtype=torch.float32)

        return pixel_values, depths_tensor, transformed_pc


    def save_transformed_pc_as_ply(self, transformed_pc: torch.Tensor,
        base_name: Optional[str] = None, out_dir: str = "plys", save_once: bool = True):
        try:
            save_every = os.environ.get("SAVE_PLY_EVERY", "0") == "1"
            if save_once and (self._saved_first_ply and not save_every):
                return

            if isinstance(transformed_pc, torch.Tensor):
                pc_np = transformed_pc.detach().cpu().numpy()
            else:
                pc_np = np.asarray(transformed_pc)

            pts = pc_np[:, 0:3].astype(np.float32)  # xyz
            cols = pc_np[:, 3:6].astype(np.float32)  # rgb

            cmax = float(cols.max()) if cols.size else 0.0
            if cmax <= 1.5:
                cols = np.clip(cols * 255.0, 0, 255)
            cols_uint8 = cols.astype(np.uint8)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            if base_name is None:
                base = f"pc_after_transform_{ts}"
            else:
                base = base_name

            out_dir = os.path.abspath(out_dir)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{base}.ply")
            save_point_cloud_as_ply(out_path, pts, cols_uint8)
            print(f"[save_transformed_pc_as_ply] Saved {pts.shape[0]} pts -> {out_path}", flush=True)

            self._saved_first_ply = True
        except Exception as e:
            print(f"[save_transformed_pc_as_ply][WARN] {e}", flush=True)
