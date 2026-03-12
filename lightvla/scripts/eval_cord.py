from xrocs.common.data_type import Joints
from xrocs.core.config_loader import ConfigLoader
from xrocs.utils.logger.logger_loader import logger
from xrocs.core.station_loader import StationLoader
import rclpy
from rclpy.node import Node


from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig
from lightvla.utils.utils import get_limit_action
from lightvla.scripts.policy_prepare_cord import LightVLANetInference
from lightvla.utils.utils import print_color
from lightvla.robot_devices.robots.tianyi.slamtec_chassis_ros2 import SlamtecChassisRos2
import time
import numpy as np 
from pathlib import Path
import copy
import torch
from torch import Tensor
from lightvla.common.utils.utils import init_logging
import threading
from pynput import keyboard
import tkinter as tk
from tkinter import simpledialog
from lightvla.robot_devices.robots.tianyi.base_silan import Base

task_description = 'open_and_go_through_door'

task_end_label = torch.tensor([[0.]], dtype=torch.float)

input_history = []  # To store the history of inputs
task_enter = False
preparing = True


def prompt_window():
    global input_history, task_description, task_enter

    # Create a Tkinter root window (hidden)
    root = tk.Tk()
    root.withdraw()  # Hide the root window

    while True:
        # Prompt the user for input
        user_input = simpledialog.askstring(
            "Input", 
            "Enter a new task description:", 
            initialvalue=task_description
        )

        if user_input is not None:  # If the user didn't cancel the dialog
            task_description = user_input  # Update var with the new string value
            input_history.append(task_description)  # Add to history
            task_enter = True # set enter to True
            print(f"Updated task description to '{task_description}'. History: {input_history}")
        else:
            print("User canceled the input.")

        # Keep the window alive by re-entering the loop
        root.update()


def on_press(key):
    global preparing
    global is_break
    global is_next_task
    global is_up

    try:
        if key == keyboard.Key.enter:
            preparing = False
        if key == keyboard.Key.esc:
            is_break = True
            print("触发中断")
        if key == keyboard.Key.tab:
            is_next_task = True
            print('next task')
        if key == keyboard.Key.up:
            is_up = False


    except AttributeError:
        pass

def start_keyboard_listener():
    with keyboard.Listener(on_press=on_press) as listener:
        listener.join()

def convert_array_to_dict(arr):
    """
    将30维数组转换为指定的字典结构, 保持ndarray格式
    
    参数:
    arr: 30维的numpy数组
    
    返回:
    dict: 按照指定结构组织的字典, 值保持为ndarray
    """
    # 确保输入是numpy数组
    arr = np.array(arr, dtype=np.float64)
    # 检查数组维度
    if arr.shape[0] != 30:
        raise ValueError(f"输入数组必须是30维, 当前维度为: {arr.shape[0]}")
    
    # 构建字典结构，保持ndarray格式
    data = {
        'arm': {
            'position': {
                'left': arr[0:7],    # 前7个元素
                'right': arr[7:14]   # 7到14个元素
            }
        },
        'hand': {
            'position': {
                'left': arr[14:20],  # 14到20个元素
                'right': arr[20:26]  # 20到26个元素
            }
        },
        'waist': {
            'position': [arr[26]]         # 第26个元素（单个值）
        }
    }
    
    return data

class DataInference:
    def __init__(self, config_path = None, is_online_temporal_ensembler = False, is_single_task: bool = False):
        if config_path == None:
            config_path = "/home/eai/Documents/configuration.toml"
        cfg_loader = ConfigLoader(config_path)
        self.cfg_dict = cfg_loader.get_config()
        station_loader = StationLoader(self.cfg_dict)
        self.robot_station = station_loader.generate_station_handle()
        self.robot_station.connect()
        self.episode_length = 20000
        self.max_episode = 2000
        self.is_online_temporal_ensembler = is_online_temporal_ensembler
        self.is_single_task = is_single_task
        node = Node('my_chassis_controller')
        self.chassis_ros = SlamtecChassisRos2(node)
        
        self.joint_lower_bounds = np.deg2rad([-170.0, -15.0, -170.0, -150.0, -170.0, -45.0, -95.0, -170.0, -150.0, -170.0, -150.0, -170.0, -45.0, -75.0])   # (14,)
        self.joint_upper_bounds = np.deg2rad([170.0, 150.0, 170.0, 15.0, 170.0, 60.0, 75.0, 170.0, 15.0, 170.0, 15.0, 170.0, 60.0, 95.0])   # (14,)


    def prepare(self):
        _robot = self.robot_station.get_robot_handle()['robot']
        home_left = self.cfg_dict['robot']['arm']['home']['left']
        home_right = self.cfg_dict['robot']['arm']['home']['right']
        home = np.concatenate((home_left, home_right))
        home = Joints(home, len(home))
        _robot.reach_target_joint(home)

        for gripper in self.robot_station.get_gripper_handle().values():
            gripper.open()
        time.sleep(2)
        logger.success('Resetting to home success!')

    def go_home(self, file_path, home_idx=0):
        # file_path='/media/ps/13d3ab42-2a23-486e-9c99-9674156b287b/pkl_data/turn_on_light_switch_set_position/0612_131038'
        file_path=Path(file_path)
        pkl_files = sorted(file_path.glob("*.pkl"))
        import pickle
        if not pkl_files:
            raise FileNotFoundError(f"No .pkl files found in {file_path}")
        home_leg_waist = {
        "leg":{
            "position": [0.05, 0.5],
            },
        "waist":{
            "position": [0, -0.05],
            }
        }

        self.robot_station.step(home_leg_waist)

        with open(pkl_files[home_idx], 'rb') as f:
            data = pickle.load(f)
            if len(data['control']['waist']['robot'])==2:
                data['control']['waist']['robot'][1]=-0.05 # TODO
            self.slow_motion(data)


    def slow_motion(self, data):
        for slow_num in range(40):
            obs = self.robot_station.get_obs()

            data_limited=copy.deepcopy(data)
            arm_pose_limit_left=get_limit_action(obs['arm_joints']['left'], data['control']['arm']['position']['left'], max_degree=2+slow_num*0.6)
            arm_pose_limit_right=get_limit_action(obs['arm_joints']['right'], data['control']['arm']['position']['right'], max_degree=2+slow_num*0.6)

            data_limited['control']['arm']['position']['left']=arm_pose_limit_left
            data_limited['control']['arm']['position']['right']=arm_pose_limit_right
            data_limited['control']['waist']['position']=data['control']['waist']['robot']
            obs = self.robot_station.step(data_limited['control'])
            time.sleep(0.05)
        

    def replay(self,file_path,index=0,sleep_time=0.006):

        file_path=Path(file_path)
        pkl_files = sorted(file_path.glob("*.pkl"))
        import pickle
        if not pkl_files:
            raise FileNotFoundError(f"No .pkl files found in {file_path}")
        for pkl_file in pkl_files[index:]:
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            # data['control']['waist']['robot'][1] = -0.05

            obs = self.robot_station.step(data['control'])
            chassis_twist=data['chassis_state']['chassis_twist']
            linear_x =  chassis_twist[0]
            linear_y = chassis_twist[1]
            angular_z = chassis_twist[2]

            print([linear_x, linear_y, angular_z])

            self.chassis_ros.set_velocity(linear_x, linear_y, angular_z)
            # visualize(obs['images']['top'])
            time.sleep(sleep_time)

    def chassis_motion_forward(self, chassis_handle: Base, point: dict, acceptable_precision=0.015):
        x = point["x"]
        y = point["y"]
        yaw = point["yaw"]
        target = (x, y)
        success = 1
        while success:
            success = chassis_handle.move_to(target, mode=0, yaw=yaw, acceptable_precision=acceptable_precision)
            print('chassis retry')
            time.sleep(0.001)

    def chassis_motion_back(self, chassis_handle: Base, point: dict, acceptable_precision=0.035):
        x = point["x"]
        y = point["y"]
        yaw = point["yaw"]
        target = (x, y)
        success = 1
        count = 0
        while success:
            success = chassis_handle.inverse_move_to(target, yaw=yaw, acceptable_precision=acceptable_precision)
            print('chassis retry')
            count += 1
            if count > 3:
                success = 0
            time.sleep(0.001)
        
    def head_motion(self, robot_station, head_pos: list):
        control_head = {
            "head":{
                "position": np.array(head_pos)} 
        }
        robot_station.step(control_head)
        time.sleep(0.3)

    @torch.inference_mode()
    def inference(self, infer_model: LightVLANetInference, chassis_handle: Base, task: dict, is_use_mask: bool=False):
        global is_break
        is_break=False

        global is_next_task
        is_next_task = False
        global is_up
        is_up = True
        
        print_color("Going to start position", color="green", attrs=("bold",))
        self.go_home(task['home_fpath'])

        print_color("\nStart 🚀🚀🚀", color="green", attrs=("bold",))

        print_color("Press enter Enter to go", color="red", attrs=("bold",))
        global preparing
        while preparing:
            self.robot_station.get_obs()
        preparing = True

        global task_description
        global task_end_label
        # global task_enter

        task_limit = task['task_limit']
        task_percent_thred = task['task_percent_thred']
        task_name_list = task['task_name_list']

        task_description = task_name_list[0]
        infer_model.task_cur = task_description
        infer_model.task_end_label = task_end_label

        action_chunk_step = 0
        reset_action_chunk = False
        task_end_index = 0



        obs = self.robot_station.get_obs()
        print_color("\nStart Inference, Let's Go!", color="green", attrs=("bold",))

        task_index = 0

        points = {
            'open_and_go_through_green_door': {"x": -5.8655695764407865,
                                               "y": -0.06494186301961925,
                                               "yaw": -0.022449277235754735,},
            'open_blue_door': {"x": -3.0682349560485855,
                                "y": 0.0065726903960979174,
                                "yaw": -0.029012692108673747,},
            'open_red_door':    {"x": 0.01,
                                "y": 0.0,
                                "yaw": -0.027208667759776706,},
            'open_black_door': {"x": 3.073612453716055,
                                "y": -0.021675337186114117,
                                "yaw": -0.02957436785286304,},
            'open_slide_door': {"x": 6.276233650578959,
                                "y": -0.6640100704547369,
                                "yaw": -0.02174105002568316,},
            'after_slide_door': {"x": 7.56765013046929,
                                "y": -0.6887036757730004,
                                "yaw": -0.042827181672171026,},
            'close_slide_door': {"x": 6.276233650578959,
                                "y": -0.6640100704547369,
                                "yaw": -0.02174105002568316,},
            'go_backward_and_close_black_door': {"x": 4.463814832034306,
                                                "y": 0.013262310422612179,
                                                "yaw": -0.02999793739919276,},
            'go_backward_and_close_red_door': {"x": 1.226063200200322,
                                                "y": 0.010586988997909073,
                                                "yaw": -0.018241240297252933,},
            'close_blue_door': {"x": -0.8940591724437735,
                                "y": 0.010583253320524033,
                                "yaw": 3.1139284746442004,},
                } 
        chassis_vel = task['vel_scale']

        init_chunk_aggregation = copy.deepcopy(infer_model.chunk_aggregation)
        while True:
            # if task_enter:
            #     print('Task Entered!')
            #     print('task_cur:', infer_model.task_cur, '-->>', task_description)
            #     infer_model.task_cur = task_description
            #     task_enter = False

            if is_break:
                break

            if task_end_index > task_limit or is_next_task: # auto or manual
                is_next_task = False
                task_end_index = 0
                if task_index == len(task_name_list) - 1:
                    print_color(f"all task is completed", color="yellow", attrs=("bold",))
                    time.sleep(0.001)
                    break
                current_task = task_name_list[task_index]
                next_task = task_name_list[task_index+1]
                task_index += 1

                if not self.is_single_task:
                    print_color(f"current task: {current_task} is completed", color="yellow", attrs=("bold",))
                    print_color(f"next task is: {next_task}", color="yellow", attrs=("bold",))
                    if next_task == "open_blue_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = init_chunk_aggregation
                        task_description  = 'open_blue_door'
                        self.chassis_motion_forward(chassis_handle, points['open_blue_door']) # block
                        is_next_task=False
                        self.head_motion(self.robot_station, head_pos=[0, 0.08, 0.3]) # blue: [0, 0.08, 0.3], red and white: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "go_through_blue_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = init_chunk_aggregation
                        task_description = 'go_through_blue_door'
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, 0.]) # blue: [0, 0.08, 0.3], red and white: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "open_red_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = init_chunk_aggregation
                        task_description = 'open_red_door'
                        self.chassis_motion_forward(chassis_handle, points['open_red_door']) # block
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, -0.3]) # blue: [0, 0.08, 0.3], red and white: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "go_through_red_door":
                        task_percent_thred = 0.001 #TODO
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = init_chunk_aggregation
                        task_description = 'go_through_red_door'
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, 0.0]) # blue: [0, 0.08, 0.3], red and white: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "open_black_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation =  15 #init_chunk_aggregation
                        task_description = 'open_black_door'
                        self.chassis_motion_forward(chassis_handle, points['open_black_door']) # block
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, -0.3]) # blue: [0, 0.08, 0.3], red and black: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "go_through_black_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = init_chunk_aggregation
                        task_description = 'go_through_black_door'
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, 0.0]) # blue: [0, 0.08, 0.3], red and black: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "open_slide_door":
                        task_percent_thred = 0.85 #task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = 50 # init_chunk_aggregation # TODO
                        task_description = 'open_slide_door'
                        self.chassis_motion_forward(chassis_handle, points['open_slide_door']) # block
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, 0.0]) # blue: [0, 0.08, 0.3], red and black: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    # elif next_task == "after_slide_door":
                    #     infer_model.all_time_actions[...] = 0.
                    #     chassis_vel = task['vel_scale']
                    #     infer_model.chunk_aggregation = init_chunk_aggregation
                    #     task_description = 'after_slide_door'
                    #     self.go_home(task['home_fpath'])
                    #     self.chassis_motion_forward(chassis_handle, points['after_slide_door']) # block
                    #     task_end_index = task_limit + 5 #TODO
                    #     obs = self.robot_station.get_obs()
                    elif next_task == "close_slide_door":
                        task_percent_thred = 2.86 #task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = 50 #init_chunk_aggregation
                        task_description = 'close_slide_door'
                        # self.go_home(task['home_fpath'])
                        # self.chassis_motion_back(chassis_handle, points['close_slide_door']) # block
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, 0.0]) # blue: [0, 0.08, 0.3], red and black: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "go_backward_and_close_black_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = 28 # init_chunk_aggregation
                        task_description = 'go_backward_and_close_black_door'
                        self.go_home(task['home_fpath'])
                        self.chassis_motion_back(chassis_handle, points['go_backward_and_close_black_door']) # block
                        is_next_task=False
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, 0.0]) # blue: [0, 0.08, 0.3], red and white: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "go_backward_and_close_red_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        chassis_vel = task['vel_scale']
                        infer_model.chunk_aggregation = 25 # init_chunk_aggregation
                        task_description = 'go_backward_and_close_red_door'
                        self.chassis_motion_back(chassis_handle, points['go_backward_and_close_red_door']) # block
                        self.head_motion(self.robot_station, head_pos=[0, 0.0, 0.0]) # blue: [0, 0.08, 0.3], red and white: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                    elif next_task == "close_blue_door":
                        task_percent_thred = task['task_percent_thred']
                        infer_model.all_time_actions[...] = 0.
                        infer_model.eval_cfg.chunk_aggregation = init_chunk_aggregation
                        chassis_vel = task['vel_scale']
                        task_description = 'close_blue_door'
                        self.chassis_motion_back(chassis_handle, points['close_blue_door']) # block
                        self.head_motion(self.robot_station, head_pos=[0, 0.1, 0.0]) # blue: [0, 0.08, 0.3], red and white: [0, 0.0, -0.3]
                        obs = self.robot_station.get_obs()
                else:
                    print_color(f"current task: {current_task} is completed", color="yellow", attrs=("bold",))
                    time.sleep(0.001)
                    break

            infer_model.task_cur = task_description

            obs['hand_joints']['left'] /= 1000
            obs['hand_joints']['right'] /= 1000
            
            start = time.perf_counter()
            pred_action, pred_cond = infer_model.infer(obs=obs, is_use_mask=is_use_mask)
            end = time.perf_counter()
            print('total infer freq: ', 1/ (end - start))

            # task completion prediction
            task_percent_prob = torch.sigmoid(pred_cond['task_percent'].squeeze())
            task_percent_prob = task_percent_prob.cpu().numpy()
            print_color(f"task_percent_prob: {task_percent_prob:.5f}", color="green", attrs=("bold",))
            task_end_label = task_percent_prob > task_percent_thred
            if task_end_label:
                task_end_index += 1

            if action_chunk_step == (infer_model.max_episode_len - 10):
                print('End of max_episode_len, reset action chunking matrix !!!')
                action_chunk_step = 0
                reset_action_chunk = True

            start_ensembler = time.perf_counter()
            if self.is_online_temporal_ensembler:
                if infer_model.temporal_ensemble_coeff is not None:
                    pred_action = infer_model.temporal_ensembler_online.update(pred_action)
            else:
                pred_action = infer_model.temporal_ensembler_offline(step=action_chunk_step,
                                                                     pred_action=pred_action,
                                                                     reset=reset_action_chunk) # TODO
            end_ensembler = time.perf_counter()
            # print('ensembler freq: ', 1 / (end_ensembler - start_ensembler))

            pred_action = pred_action.squeeze().cpu().detach().numpy()
            pred_action[:14] = np.clip(pred_action[:14], self.joint_lower_bounds, self.joint_upper_bounds)
            pred_action[14:26] *= 1000
            pred_action[14:26] = np.clip(pred_action[14:26], 0, 1000)

            pred_action_dict = convert_array_to_dict(pred_action)

            linear_x =  pred_action[27] * chassis_vel
            linear_y = pred_action[28] * chassis_vel
            angular_z = pred_action[29] * chassis_vel

            # print([linear_x, linear_y, angular_z])

            self.chassis_ros.set_velocity(linear_x, linear_y, angular_z)

            obs = self.robot_station.step(pred_action_dict)


            if action_chunk_step % 20 == 0:
                print_color(f"current task: {infer_model.task_cur}", color="yellow", attrs=("bold",))
            if reset_action_chunk:
                reset_action_chunk = False

            action_chunk_step += 1


if __name__=="__main__":
    init_logging()
    # 初始化推理类
    torch.set_float32_matmul_precision('high')
    config_path = "/home/eai/Documents/configuration.toml"
    data = DataInference(config_path=config_path, is_online_temporal_ensembler=False, is_single_task=True)

    # 加载模型 
    pretrained_name_or_path = Path('/home/eai/lightVLA_gary/outputs/train/bg_cord_v2/step_100000') #  冻结vlm
    # pretrained_name_or_path = Path('/home/eai/lightVLA_gary/outputs/train/new_v1/step_70000') # 只冻结视觉参数，

    config: LightVLAConfig = LightVLAConfig.from_pretrained(pretrained_name_or_path)
    config.pretrained_name_or_path = pretrained_name_or_path
    config.pre_save_norm_train = "/home/eai/lightVLA_gary/project-dexhand/bg_door_task_norms/task_norm_stats_train.pkl"
    config.internvl_path = '/home/eai/lightVLA_gary/project-dexhand/InternVL3_5-1B'

    config.chunk_aggregation = 50 # defalut, global
    infer_model = LightVLANetInference(config)

    # init_head_leg_waist = {
    #     "head":{
    #         "position": np.array([0, 0.08, 0.3])}, # blue: open: [0, 0.08, 0.3], close: [0, 0.1, 0.], red and white: [0, 0.0, -0.3]
    #     "leg":{
    #         "robot": [
    #             {"name": 51, "pos": 0.05, "spd": 0.05, "cur": 3.0},
    #             {"name": 52, "pos": 0.5, "spd": 0.05, "cur": 3.0}
    #         ]},
    #     "waist":{
    #         "robot": [
    #             {"name": 31, "pos": 0, "spd": 0.05, "cur": 3.0},
    #             {"name": 32, "pos": -0.05, "spd": 0.05, "cur": 3.0}
    #         ]}
    # }
    init_head_leg_waist = {
        "head":{
            "position": np.array([0, 0.08, 0.3])}, # blue: open: [0, 0.08, 0.3], close: [0, 0.1, 0.], red and white: [0, 0.0, -0.3]
        "leg":{
            "position": [0.05, 0.5],
            },
        "waist":{
            "position": [0, -0.05],
            }
    }

    data.robot_station.step(init_head_leg_waist)

    listener_thread = threading.Thread(target=start_keyboard_listener, daemon=True)
    listener_thread.start()

    # Run the GUI in a separate thread to avoid blocking the main loop
    # interactive_gui = threading.Thread(target=prompt_window, daemon=True)
    # interactive_gui.start()
    # time.sleep(1.)
    
    # 执行推理
    file_path_blue = "/home/eai/dexVLA_gary/home_pos/blue"
    file_path_red = "/home/eai/dexVLA_gary/home_pos/red"
    file_path_black = "/home/eai/dexVLA_gary/home_pos/black"
    tasks = {
            # "task_name_list": ['open_and_go_through_green_door', 'open_blue_door', 'go_through_blue_door', 'open_red_door', 'go_through_red_door', 
            #                    'open_black_door', 'go_through_black_door', 'open_slide_door', 'close_slide_door', 'go_backward_and_close_black_door', 
            #                    'go_backward_and_close_red_door', 'close_blue_door'],
            "task_name_list": [ 'open_blue_door', 'go_through_blue_door'],
            # "task_name_list": ['close_slide_door', 
            #                    'open_black_door', 'go_through_black_door', 'open_slide_door', 'after_slide_door', 'close_slide_door', 'go_backward_and_close_black_door', 
            #                    'go_backward_and_close_red_door', 'close_blue_door'],
            "task_limit": 30,
            "task_percent_thred": 0.7,
            "vel_scale": 1.0,
            "home_fpath": file_path_black,
            "home_fpath_black": file_path_black
        }
    # data.replay(file_path=file_path_blue)
    
    # http://192.168.41.6:1448/index.html
    chassis_handle = Base(host_ip='192.168.41.6')
    data.inference(infer_model=infer_model, chassis_handle=chassis_handle, task=tasks)

