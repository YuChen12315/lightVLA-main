'''
Author: Yu-Chen
Mail: qewasd243698@163.com
Date: 2025-09-4 15:00:00
Version: v1
File: 
Brief: 
'''
#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import requests
import json
import sys
import time
import numpy as np
import requests
import time
from typing import Dict, Any, Optional, List, Tuple
from xrocs.utils.logger.logger_loader import logger


class NavigateController:
    """导航API服务类（单例模式）"""

    # 单例实例
    _instance: Optional['NavigateController'] = None

    def __new__(cls, config: Dict[str, Any] = None):
        """
        创建或返回单例实例

        Args:
            config: 配置字典, 包含API地址等信息

        Returns:
            NavigateController: 服务实例
        """
        # 如果没有实例，创建新实例
        if cls._instance is None:
            cls._instance = super(NavigateController, cls).__new__(cls)
            cls._instance._initialized = False

        return cls._instance

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化导航API服务

        Args:
            config: 配置字典, 包含API地址等信息
        """
        # 如果已经初始化过，直接返回
        if hasattr(self, '_initialized') and self._initialized:
            return

        # 配置日志
        self._logger = config.get("logger", logger)

        self._config = config or {}
        self._base_url = self._config.get('navigation_api_url', 'http://localhost:5000')
        self._timeout = self._config.get('request_timeout', 100)
        self._max_retries = self._config.get('max_retries', 3)
        self._retry_interval = self._config.get('retry_interval', 1.0)
        self._speed_ratio = self._config.get('speed_ratio', 1.0)
        self._logger.info(f"NavigateController initialized with base_url: {self._base_url}")

        # 标记为已初始化
        self._initialized = True

    @classmethod
    def reset(cls):
        """重置单例实例"""
        cls._instance = None

    def perform_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        if "type" not in task:
            raise ValueError("Task type is required")

        if task['type'] == 'navigate_point':
            return self.perform_navigate_point(task['content'])
        elif task['type'] == 'cancel_navigation':
            return {"is_canceled": self.cancel_navigation()}
        elif task['type'] == 'rotate_to_angle':
            return self.perform_rotate_to_angle(task['content'], task['type'])
        elif task['type'] == 'rotate_angle':
            return self.perform_rotate_to_angle(task['content'], task['type'])
        elif task['type'] == 'validate_navigate_point':
            return {"is_valid": self.validate_navigate_point(task['content'])}

        raise ValueError(
            f"Invalid task type: {task['type']}, Only support navigate_point, cancel_navigation, rotate_to_angle, validate_navigate_point")

    def perform_navigate_point(self, navigate_point: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行导航任务

        Args:
            navigate_point: 导航点信息，包含位置和朝向等数据
                {
                    'x': float,
                    'y': float,
                    'timeout': float (optional)
                }

        Returns:
            Dict: 导航结果 [state.status为4表示action已结束, 此时通过result判断成功与否;]
                          [status:(0:NewBorn, 1:Working, 3:Paused, 4:Done), result:(0:Success, -1: Failed, -2: Aborted)]
            {
                "action_id": response["action_id"],
                "state": {
                    "reason": "",
                    "result": 0,
                    "status": 4
                }
            }
        """
        self._logger.info(f"Starting navigation to point: {navigate_point}")
        try:
            # 验证导航点数据
            self._logger.debug("Validating navigation point...")
            is_valid = self.validate_navigate_point(navigate_point)
            if not is_valid:
                self._logger.error(f"Navigation point is not reachable: {navigate_point}")
                raise Exception("Navigation point is not reachable")

            # 发送导航请求
            self._logger.debug("Sending navigation request...")
            response = self._send_navigation_request(navigate_point)
            self._logger.info(f"Navigation request sent successfully, action_id: {response['action_id']}")

            # 等待导航完成
            self._logger.debug(f"Waiting for action {response['action_id']} to complete...")
            result = self._wait_for_action_complete(response['action_id'])
            self._logger.info(f"Navigation action completed with result: {result}")

            if result['state']['result'] != 0:
                # 导航未正常结束
                self._logger.error(f"Navigation failed with state: {result['state']}")
                raise Exception("Navigation failed, skip this task")

            return result

        except requests.exceptions.RequestException as e:
            self._logger.error(f"Navigation API request failed: {e}", exc_info=True)
            raise Exception(f"Navigation API communication error: {str(e)}")
        except Exception as e:
            self._logger.error(f"Navigation task failed: {e}", exc_info=True)
            raise Exception(f"Navigation task failed: {str(e)}")

    def validate_navigate_point(self, navigate_point: Dict[str, Any]) -> bool:
        """
        验证导航点数据的完整性, 及是否导航点可达

        Args:
            navigate_point: 导航点信息
                {
                    'x': float,
                    'y': float
                }

        Returns:
            bool: 导航点是否可达

        Raises:
            Exception: 当参数无效时抛出异常
        """
        required_fields = ['x', 'y']
        for field in required_fields:
            if field not in navigate_point:
                self._logger.error(f"Missing required field: {field}")
                raise Exception(f"Missing required field: {field}")

        if not isinstance(navigate_point['x'], (int, float)):
            self._logger.error("Invalid x coordinate")
            raise Exception("Invalid x coordinate")
        if not isinstance(navigate_point['y'], (int, float)):
            self._logger.error("Invalid y coordinate")
            raise Exception("Invalid y coordinate")

        navigate_point_transformed = {
            "target": {
                "x": float(navigate_point['x']),
                "y": float(navigate_point['y'])
            },
            "timeout": 100
        }

        # 检查导航点是否可达
        endpoint = f"{self._base_url}/api/core/motion/v1/:search_path"
        self._logger.info(f"Checking navigation point: {navigate_point_transformed}")

        def check_path():
            response = requests.post(
                endpoint,
                json=navigate_point_transformed,
                timeout=self._timeout,
                headers={
                    'accept': 'application/json',
                    'Content-Type': 'application/json'
                },
            )

            try:
                response.raise_for_status()
                return True
            except Exception as e:
                return False

        return check_path()

    def _send_navigation_request(self, navigate_point: Dict[str, Any]) -> Dict[str, Any]:
        """
        发送导航请求到API服务器
        action_content = {
            "action_name": "slamtec.agent.actions.MoveToAction",
            "options": {
                "target": {
                    "x": 0,
                    "y": 0,
                    "z": 0
                },
                "move_options": {
                    "mode": 0,
                    "flags": [],
                    "yaw": 0,
                    "acceptable_precision": 0,
                    "fail_retry_count": 0,
                    "speed_ratio": 0
                }
            }
        }

        Returns:
            response: 导航请求响应
            {
                "action_id": 70,
                "action_name": "slamtec.agent.actions.MoveToAction",
                "stage": "",
                "state": {
                    "reason": "",
                    "result": 0,
                    "status": 0
                }
            }
        """
        endpoint = f"{self._base_url}/api/core/motion/v1/actions"
        self._logger.info(f"Sending navigation request to {endpoint}")

        action_content = {
            "action_name": "slamtec.agent.actions.MoveToAction",
            "options": {
                "target": {
                    "x": navigate_point['x'],
                    "y": navigate_point['y']
                },
                "move_options": {
                    "flags": ["precise"],
                    "mode": 0,
                    "speed_ratio": self._speed_ratio
                }
            }
        }
        if 'yaw' in navigate_point:
            action_content['options']['move_options']['yaw'] = float(navigate_point['yaw'])
            action_content['options']['move_options']['flags'] = [
                "precise", "with_yaw",
                "fail_retry_count",
                "find_path_ignoring_dynamic_obstacles"
            ]
            action_content['options']['move_options']['fail_retry_count'] = 3

        def send_request():
            response = requests.post(
                endpoint,
                json=action_content,
                headers={
                    'accept': 'application/json',
                    'Content-Type': 'application/json'
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            return response.json()

        return send_request()

    def _wait_for_action_complete(self, action_id: int) -> Dict[str, Any]:
        """
        等待action操作任务完成并返回结果

        Returns:
            Dict: action操作结果[state.status为4表示action已结束, 返回response]
            {
                "action_id": 0,
                "action_name": "string",
                "stage": "GOING_TO_TARGET",
                "state": {
                    "status": 0,
                    "result": 0,
                    "reason": ""
                }
            }
        """

        endpoint = f"{self._base_url}/api/core/motion/v1/actions/{action_id}"
        timeout = time.time() + self._config.get('navigation_timeout', 300)  # 5分钟超时

        while time.time() < timeout:
            try:
                response = requests.get(
                    endpoint,
                    timeout=self._timeout,
                )
                response.raise_for_status()
                res = response.json()

                if res['state']['status'] == 4:
                    return res

                time.sleep(self._config.get('status_check_interval', 0.1))

            except requests.exceptions.RequestException as e:
                self._logger.warn(f"Status check failed: {e}")
                time.sleep(self._retry_interval)

        self._logger.error("Navigation task timeout")
        raise Exception("Navigation task timeout")

    def cancel_navigation(self) -> bool:
        """取消当前导航任务"""
        try:
            endpoint = f"{self._base_url}/api/core/motion/v1/actions/:current"
            response = requests.delete(
                endpoint,
                timeout=self._timeout,
            )
            response.raise_for_status()
            return True

        except requests.exceptions.RequestException as e:
            self._logger.error(f"Failed to stop navigation: {e}")
            raise Exception(f"Failed to stop navigation: {str(e)}")

    def get_robot_pose(self) -> List[float]:
        """
        获取机器人当前位姿

        Returns:
            List[float]: [x, y, yaw] 形式的位置

        Raises:
            Exception: 当API请求失败时抛出
        """
        endpoint = f"{self._base_url}/api/core/slam/v1/localization/pose"
        self._logger.info(f"Getting robot pose from: {endpoint}")

        try:
            # 发送GET请求
            response = requests.get(
                endpoint,
                timeout=self._timeout,
                headers={'accept': 'application/json'},
            )

            # 检查请求是否成功
            response.raise_for_status()

            # 解析JSON响应
            data = response.json()

            # 提取位姿信息
            x = data.get("x", 0.0)
            y = data.get("y", 0.0)
            yaw = data.get("yaw", 0.0)

            self._logger.info(f"Successfully got robot pose: x={x}, y={y}, yaw={yaw}")
            return [x, y, yaw]
        except requests.RequestException as e:
            self._logger.error(f"Failed to get robot pose: {str(e)}")
            raise Exception(f"Failed to get robot pose: {str(e)}")

    def perform_rotate_to_angle(self, rotate_to_angle: Dict[str, Any], task_type="rotate_to_angle") -> Dict[str, Any]:
        """
        执行旋转任务

        Args:
            rotate_to_angle: 旋转信息
                {
                    'angle': float
                }

        Returns:
            Dict: 旋转结果
        """
        try:
            # 发送旋转请求
            if task_type == "rotate_to_angle":
                response = self._send_rotate_to_angle_request(rotate_to_angle)
            elif task_type == "rotate_angle":
                response = self._send_rotate_angle_request(rotate_to_angle)

            # 等待action操作完成
            result = self._wait_for_action_complete(response['action_id'])

            if result['state']['result'] == 1:
                self._logger.error("Rotation failed, skip this task")
            elif result['state']['result'] == -2:
                self._logger.error("Rotation aborted, skip this task")

            return result

        except requests.exceptions.RequestException as e:
            self._logger.error(f"Rotation API request failed: {e}")
            raise Exception(f"Rotation API communication error: {str(e)}")
        except Exception as e:
            self._logger.error(f"Rotate to angle task failed: {e}")
            raise Exception(f"Rotate to angle task failed: {str(e)}")

    def _send_rotate_to_angle_request(self, rotate_to_angle: Dict[str, Any]) -> Dict[str, Any]:
        """发送旋转请求到API服务器"""
        endpoint = f"{self._base_url}/api/core/motion/v1/actions"
        action_content = {
            "action_name": "slamtec.agent.actions.RotateToAction",
            "options": {
                "angle": rotate_to_angle['angle']
            }
        }

        self._logger.info(f"Executing rotate to angle: {rotate_to_angle['angle']:.3f}")
        self._logger.info(f"Sending rotate to angle request to {endpoint}")

        def send_request():
            response = requests.post(
                endpoint,
                json=action_content,
                headers={
                    'accept': 'application/json',
                    'Content-Type': 'application/json'
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            return response.json()

        return send_request()

    def _send_rotate_angle_request(self, rotate_to_angle: Dict[str, Any]) -> Dict[str, Any]:
        """发送旋转请求到API服务器"""
        endpoint = f"{self._base_url}/api/core/motion/v1/actions"
        action_content = {
            "action_name": "slamtec.agent.actions.RotateAction",
            "options": {
                "angle": rotate_to_angle['angle']
            }
        }

        self._logger.info(f"Executing rotate to angle: {rotate_to_angle['angle']:.3f}")
        self._logger.info(f"Sending rotate to angle request to {endpoint}")

        def send_request():
            response = requests.post(
                endpoint,
                json=action_content,
                headers={
                    'accept': 'application/json',
                    'Content-Type': 'application/json'
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            return response.json()

        return send_request()

    def perform_telecontrol(self, direction_str, duration=0) -> Dict[str, Any]:
        """
        执行遥控任务
        """
        self._logger.info(f"Starting telecontrol direction by : {direction_str}")
        try:
            # 发送导航请求
            self._logger.debug("Sending navigation request...")
            if direction_str == 'go_home':
                response = self._send_go_home_request()
            else:
                response = self._send_move_by_request(direction_str, duration)
            self._logger.info(f"Navigation request sent successfully, action_id: {response['action_id']}")

            # 等待导航完成
            self._logger.debug(f"Waiting for action {response['action_id']} to complete...")
            result = self._wait_for_action_complete(response['action_id'])
            self._logger.info(f"Navigation action completed with result: {result}")

            if result['state']['result'] != 0:
                # 导航未正常结束
                self._logger.error(f"Navigation failed with state: {result['state']}")
                raise Exception("Navigation failed, skip this task")

            return result

        except requests.exceptions.RequestException as e:
            self._logger.error(f"Navigation API request failed: {e}", exc_info=True)
            raise Exception(f"Navigation API communication error: {str(e)}")
        except Exception as e:
            self._logger.error(f"Navigation task failed: {e}", exc_info=True)
            raise Exception(f"Navigation task failed: {str(e)}")

    def _send_move_by_request(self, direction_str, duration=500) -> Dict[str, Any]:
        """
        发送导航请求到API服务器
        action_content = {
            "action_name": "slamtec.agent.actions.MoveByAction",
            "options": {
                "direction": 0,   # 0 前进，1后退，2右转，3左转
                "duration": 500,  # ms
            }
        }

        Returns:
            response: 导航请求响应
        """
        direction_to_id = {
            'forward': 0,
            'backward': 1,
            'right': 2,
            'left': 3,
        }
        assert direction_str in direction_to_id
        endpoint = f"{self._base_url}/api/core/motion/v1/actions"
        self._logger.info(f"Sending navigation request to {endpoint}")

        action_content = {
            "action_name": "slamtec.agent.actions.MoveByAction",
            "options": {
                "direction": direction_to_id[direction_str],
                "duration": duration,  # ms
            }
        }

        def send_request():
            response = requests.post(
                endpoint,
                json=action_content,
                headers={
                    'accept': 'application/json',
                    'Content-Type': 'application/json'
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            return response.json()

        return send_request()

    def _send_go_home_request(self) -> Dict[str, Any]:
        """
        发送导航请求到API服务器
        action_content = {
            "action_name": "slamtec.agent.actions.MoveByAction",
            "options": {
                "direction": 0,   # 0 前进，1后退，2右转，3左转
                "duration": 500,  # ms
            }
        }

        Returns:
            response: 导航请求响应
        """
        endpoint = f"{self._base_url}/api/core/motion/v1/actions"
        self._logger.info(f"Sending go home request to {endpoint}")

        action_content = {
            "action_name": "slamtec.agent.actions.GoHomeAction",
            "options": {}
        }

        def send_request():
            response = requests.post(
                endpoint,
                json=action_content,
                headers={
                    'accept': 'application/json',
                    'Content-Type': 'application/json'
                },
                timeout=self._timeout,
            )
            response.raise_for_status()
            return response.json()

        return send_request()


class Base():
    def __init__(self, host_ip='192.168.1.100'):
        self.host_ip = host_ip
        self.headers = {'Content-Type': 'application/json'}
        self.action_id = None
        self.url1 = f"http://{self.host_ip}:1448/api/core/motion/v1/actions" # POST action
        self.url2 = f"http://{self.host_ip}:1448/api/core/slam/v1/localization/pose" # GET robot pose
        self.url3 = f"http://{self.host_ip}:1448/api/core/motion/v1/actions/{{action_id}}" # GET action status and result
        self.base_url = f"http://{self.host_ip}:1448"
        # self._logger = config.get("logger", logger)
        self._timeout=100
    def _get_action_opt(self, target, mode=0, yaw=0, acceptable_precision=None):
        if acceptable_precision is not None:
            action_options = {
                "action_name": "slamtec.agent.actions.MoveToAction",
                "options": {
                    "target": {
                        "x": target[0],
                        "y": target[1],
                        "z": 0
                    },
                    "move_options": {
                        "mode": mode,
                        "flags": ['precise','with_yaw'],
                        "yaw": yaw,
                        "acceptable_precision": acceptable_precision,
                        "fail_retry_count": 0
                    }
                }
            }
        else:
            action_options = {
                "action_name": "slamtec.agent.actions.MoveToAction",
                "options": {
                    "target": {
                        "x": target[0],
                        "y": target[1],
                        "z": 0
                    },
                    "move_options": {
                        "mode": mode,
                        "flags": ['with_yaw'],
                        "yaw": yaw,
                        "fail_retry_count": 0
                    }
                }
            }
        return action_options
        
    def send_post_request(self, url, headers, json_data):
        try:
            response = requests.post(url, headers=headers, json=json_data, timeout=30)
            response.raise_for_status()
            # response.raise_for_status()
            return response.json()
            # return response
        except requests.exceptions.RequestException as e:
            print(f"POST 请求失败: {e}")
            sys.exit(1)

    def send_get_request(self, url, headers):
        try:
            response = requests.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            print(f"GET 请求失败: {e}")
            return None
        
    def get_pose(self):
        response = self.send_get_request(self.url2, self.headers)
        if response:
            pose = response.json()
            return pose
        else:
            print("获取base位姿失败")
            return None
    def _wait_for_action_complete(self, action_id: int) -> Dict[str, Any]:
        """
        等待action操作任务完成并返回结果

        Returns:
            Dict: action操作结果[state.status为4表示action已结束, 返回response]
            {
                "action_id": 0,
                "action_name": "string",
                "stage": "GOING_TO_TARGET",
                "state": {
                    "status": 0,
                    "result": 0,
                    "reason": ""
                }
            }
        """

        endpoint = f"{self.url1}/{action_id}"
        timeout = time.time() +300#+ self._config.get('navigation_timeout', 300)  # 5分钟超时

        while time.time() < timeout:
            try:
                response = requests.get(
                    endpoint,
                    timeout=self._timeout,
                )
                response.raise_for_status()
                res = response.json()

                if res['state']['status'] == 4:
                    return res

                # time.sleep(self._config.get('status_check_interval', 0.1))
                time.sleep( 0.1)

            except requests.exceptions.RequestException as e:
                # self._logger.warn(f"Status check failed: {e}")
                time.sleep(1)

        # self._logger.error("Navigation task timeout")
        raise Exception("Navigation task timeout")
    def move_to(self, target, mode=0, yaw=0, acceptable_precision=0):
        action_options = self._get_action_opt(target, mode=mode, yaw=yaw, acceptable_precision=acceptable_precision)
        response = self.send_post_request(self.url1, self.headers, action_options)
        # self._logger.info(f"Navigation request sent successfully, action_id: {response['action_id']}")

            # 等待导航完成
        # self._logger.debug(f"Waiting for action {response['action_id']} to complete...")
        result = self._wait_for_action_complete(response['action_id'])
        # self._logger.info(f"Navigation action completed with result: {result}")

        if result['state']['result'] != 0:
            # 导航未正常结束
            # self._logger.error(f"Navigation failed with state: {result['state']}")
            raise Exception("Navigation failed, skip this task")

        return result
        # if response:
        #     action_info = json.loads(response.text)
        #     self.action_id = action_info.get("action_id", None)
        #     if self.action_id:
        #         return True
        #     else:
        #         print("未收到有效的 action_id")
        #         return False
        # else:
        #     print("发送移动请求失败")
        #     return False
        
    def inverse_move_to(self, target, yaw=0, acceptable_precision=None):
        action_options = self._get_action_opt(target, mode=4, yaw=yaw, acceptable_precision=acceptable_precision)
        response = self.send_post_request(self.url1, self.headers, action_options)
        # self._logger.info(f"Navigation request sent successfully, action_id: {response['action_id']}")

            # 等待导航完成
        # self._logger.debug(f"Waiting for action {response['action_id']} to complete...")
        result = self._wait_for_action_complete(response['action_id'])
        # self._logger.info(f"Navigation action completed with result: {result}")

        if result['state']['result'] != 0:
            # 导航未正常结束
            # self._logger.error(f"Navigation failed with state: {result['state']}")
            raise Exception("Navigation failed, skip this task")

        return result
    
    def _send_rotate_to_angle_request(self, rotate_to_angle: Dict[str, Any]) -> Dict[str, Any]:
        """发送旋转请求到API服务器"""
        endpoint = f"{self.base_url}/api/core/motion/v1/actions"
        action_content = {
            "action_name": "slamtec.agent.actions.RotateToAction",
            "options": {
                "angle": rotate_to_angle['angle']
            }
        }

        def send_request():
            response = requests.post(
                endpoint,
                json=action_content,
                headers={
                    'accept': 'application/json',
                    'Content-Type': 'application/json'
                },
                timeout=100,
            )
            response.raise_for_status()
            return response.json()

        return send_request()
        
    def move_forward(self):
        cur_pose = self.get_pose()
        if cur_pose is not None:
            x = cur_pose['x'] + 0.05
            y = cur_pose['y']
            yaw = 0
            target = (x, y)
            success = self.move_to(target, mode=0, yaw=yaw, acceptable_precision=0.05)
            if success:
                return True
            else:
                print("移动请求失败")
                return False
        
    def move_back(self):
        cur_pose = self.get_pose()
        if cur_pose is not None:
            x = cur_pose['x'] - 0.05
            y = cur_pose['y']
            yaw = 0
            target = (x, y)
            success = self.move_to(target, mode=0, yaw=yaw, acceptable_precision=0.05)
            if success:
                return True
            else:
                print("移动请求失败")
                return False
    
    def move_left(self):
        cur_pose = self.get_pose()
        if cur_pose is not None:
            x = cur_pose['x'] 
            y = cur_pose['y'] 
            yaw = cur_pose['yaw'] - np.pi/18
            target = (x, y)
            success = self.move_to(target, mode=0, yaw=yaw, acceptable_precision=0.05)
            if success:
                return True
            else:
                print("移动请求失败")
                return False
    
    def move_right(self):
        cur_pose = self.get_pose()
        if cur_pose is not None:
            x = cur_pose['x'] 
            y = cur_pose['y']
            yaw = cur_pose['yaw'] + np.pi/18
            target = (x, y)
            success = self.move_to(target, mode=0, yaw=yaw, acceptable_precision=0.05)
            if success:
                return True
            else:
                print("移动请求失败")
                return False
            
    def move_char(self,char,linear_velocity=None,angular_velocity=None):
        if not linear_velocity:
            linear_velocity = self.linear_velocity
        if not angular_velocity:
            angular_velocity = self.angular_velocity
        if char == "w" or char == "H":
            self.move_forward()
        elif char == "s" or char == "P":
            self.move_back()
        elif char == "a" or char == "K":
            self.move_left()
        elif char == "d" or char == "M":
            self.move_right()
        elif char == "x":  # Stop
            print("Exit Keyboard Control")
            sys.exit(0)
        else:
            pass  # Ignore other keys
        
    def move_keyboard_win(self, interval=0.1,linear_velocity=None,angular_velocity=None):
        if not linear_velocity:
            linear_velocity = self.linear_velocity
        if not angular_velocity:
            angular_velocity = self.angular_velocity
        import msvcrt
        def getch():
            char = msvcrt.getch()
            if char == b'\xe0':
                return {
                    b'H': "up",
                    b'P': "down",
                    b'K': "left",
                    b'M': "right",
                }.get(char, None)
            else:
                return char.decode('utf-8') 
            
        while True:
            try: 
                if msvcrt.kbhit():
                    char = getch()
                    print(f'char: {char}')
                    self.move_char(char,linear_velocity=linear_velocity,angular_velocity=angular_velocity)
                    time.sleep(interval)  # Adjust delay as needed
            except KeyboardInterrupt:  # Allow Ctrl+C to exit
                break

    def move_keyboard_linux(self, interval=0.1,linear_velocity=None,angular_velocity=None):
        if not linear_velocity:
            linear_velocity = self.linear_velocity
        if not angular_velocity:
            angular_velocity = self.angular_velocity
        def getch():
            import sys
            import tty
            import termios
            fd = sys.stdin.fileno()
            old_settings = termios.tcgetattr(fd)
            try:
                tty.setraw(sys.stdin.fileno())
                char = sys.stdin.read(1)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
            return char
        while True:
            try: 
                char = getch()
                self.move_char(char,linear_velocity=linear_velocity,angular_velocity=angular_velocity)
                print(f'char: {char}')
                time.sleep(interval)  # Adjust delay as needed
            except KeyboardInterrupt:  # Allow Ctrl+C to exit
                    break

    def move_keyboard(self,interval=0.1,linear_velocity=None,angular_velocity=None):
        if not linear_velocity:
            linear_velocity = self.linear_velocity
        if not angular_velocity:
            angular_velocity = self.angular_velocity
        print(f'Start Keyboard Control ...')
        if os.name == 'nt':  # Windows
            self.move_keyboard_win(interval,linear_velocity=linear_velocity,angular_velocity=angular_velocity)
        else:  # Linux
            self.move_keyboard_linux(interval,linear_velocity=linear_velocity,angular_velocity=angular_velocity)
            
    def move_to_door():
        pass
    
    def move_open_door():
        pass
            
if __name__ == '__main__':
    base = Base(host_ip='192.168.41.6')
    point1 = {
        "x": 1.2060069689340858,
        "y": -0.004260579013714882,
        "yaw": -0.0345746559751423,
    }
    point2 = { 
        "x": 3.0543500270575867,
        "y": -0.012874666808073256,
        "yaw": -0.0283787488747107,
    }
    input("please enter ")
    success = base.move_to((point2['x'], point2['y']), yaw=point2['yaw'], acceptable_precision=0.05)
    print(1111)
    input("please enter ")
    success = base.inverse_move_to((point1['x'], point1['y']), yaw=point1['yaw'], acceptable_precision=0.01)
    print(1111)