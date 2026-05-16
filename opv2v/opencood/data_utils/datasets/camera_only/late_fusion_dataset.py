"""
Late fusion for camera.
"""

import random
from collections import OrderedDict

import numpy as np
import torch
from einops import rearrange, repeat
import opencood
from opencood.data_utils.datasets.camera_only import base_camera_dataset
from opencood.utils import common_utils


class CamLateFusionDataset(base_camera_dataset.BaseCameraDataset):
    def __init__(self, params, visualize, train=True, validate=False):
        super(CamLateFusionDataset, self).__init__(params, visualize, train,
                                                   validate)
        self.visible = params['train_params']['visible']
        self.ego_only = params['train_params'].get('ego_only', False)
        self.fix_to_diffusion = params['train_params'].get('fix_to_diffusion', False)
        self.background_channel = params['train_params'].get('background_channel', True)
        self.data_augmentation = params['train_params'].get('data_augmentation', None)
    def __getitem__(self, idx):
        data_sample = self.get_sample_random(idx)
        if self.train:
            return self.get_item_train(data_sample)
        else:
            return self.get_item_test(data_sample)

    def get_item_train(self, base_data_dict):
        processed_data_dict = OrderedDict()
        ego_id = -999
        for cav_id, cav_content in base_data_dict.items():
            if cav_content['ego']:
                ego_id = cav_id
                break
        assert ego_id != -999, "Ego vehicle not found in the dataset"
        if self.ego_only:
            selected_cav_base = base_data_dict[ego_id]
        else:
        # during training, we return a random cav's data
            selected_cav_id, selected_cav_base = \
            random.choice(list(base_data_dict.items()))

        transformation_matrix = \
            selected_cav_base['params']['transformation_matrix']
        selected_cav_processed = \
            self.get_single_cav(selected_cav_base)
        selected_cav_processed.update({'transformation_matrix':
                                           transformation_matrix})

        if self.data_augmentation is not None:
            for aug_func in self.data_augmentation:
                if aug_func['type'] == 'BevWarp':
                    # warp gt bev label with to-ego transformation matrix by probability
                    if torch.rand(1).item() < aug_func['args']['prob']:
                        aug_matrix = transformation_matrix
                    else:
                        aug_matrix = np.eye(transformation_matrix.shape[0])
                    selected_cav_processed.update({'aug_matrix': aug_matrix})
                elif aug_func['type'] == 'EgoBEVRplace':
                    # randomly replace gt bev label with ego bev label by probability
                    if torch.rand(1).item() < aug_func['args']['prob']:
                        aug_matrix = transformation_matrix
                        ego_processed = self.get_single_cav(base_data_dict[ego_id])
                        selected_cav_processed['gt']['static_bev'] = ego_processed['gt']['static_bev']
                    else:
                        aug_matrix = np.eye(transformation_matrix.shape[0])
                    selected_cav_processed.update({'aug_matrix': aug_matrix})
                else:
                    raise ValueError(f"Unknown data augmentation type: {aug_func['type']}")

        processed_data_dict.update({'ego': selected_cav_processed})

        return processed_data_dict

    def get_item_test(self, base_data_dict):
        processed_data_dict = OrderedDict()
        ego_id = -999
        ego_lidar_pose = []

        # first find the ego vehicle's lidar pose
        for cav_id, cav_content in base_data_dict.items():
            if cav_content['ego']:
                ego_id = cav_id
                ego_lidar_pose = cav_content['params']['lidar_pose']
                break

        assert cav_id == list(base_data_dict.keys())[
            0], "The first element in the OrderedDict must be ego"
        assert ego_id != -999
        assert len(ego_lidar_pose) > 0

        # loop over all CAVs to process information
        for cav_id, selected_cav_base in base_data_dict.items():
            distance = common_utils.cav_distance_cal(selected_cav_base,
                                                     ego_lidar_pose)
            if distance > opencood.data_utils.datasets.COM_RANGE:
                continue

            # find the transformation matrix from current cav to ego.
            # this is used to project prediction to the right space
            transformation_matrix = \
                selected_cav_base['params']['transformation_matrix']

            selected_cav_processed = \
                self.get_single_cav(selected_cav_base)
            selected_cav_processed.update({'transformation_matrix':
                                               transformation_matrix})
            #selected_cav_processed.update({'aug_matrix': transformation_matrix})

            processed_data_dict.update({cav_id: selected_cav_processed})

        return processed_data_dict

    def get_single_cav(self, selected_cav_base):
        """
        Process the cav data in a structured manner for late fusion.

        Parameters
        ----------
        selected_cav_base : dict
            The dictionary contains a single CAV's raw information.

        Returns
        -------
        selected_cav_processed : dict
            The dictionary contains the cav's processed information.
        """
        selected_cav_processed = OrderedDict({'camera': OrderedDict()})

        # preprocess the input rgb image and extrinsic params first
        for camera_id, camera_data in selected_cav_base['camera_np'].items():
            camera_data = self.pre_processor.preprocess(camera_data)

            camera_intrinsic = \
                selected_cav_base['camera_params'][camera_id][
                    'camera_intrinsic']
            cam2ego = \
                selected_cav_base['camera_params'][camera_id][
                    'camera_extrinsic_to_ego']

            camera_dict = {
                'data': camera_data,
                'intrinsic': camera_intrinsic,
                'extrinsic': cam2ego
            }

            selected_cav_processed['camera'].update({camera_id:
                                                         camera_dict})

        # process the groundtruth
        if self.visible:
            dynamic_bev = \
                self.post_processor.generate_label(
                    selected_cav_base['bev_visibility.png' if self.train
                    else 'bev_visibility_corp.png'])
        else:
            dynamic_bev = \
                self.post_processor.generate_label(
                    selected_cav_base['bev_dynamic.png'])
        road_bev = \
            self.post_processor.generate_label(
                selected_cav_base['bev_static.png'])
        lane_bev = \
            self.post_processor.generate_label(
                selected_cav_base['bev_lane.png'])
        static_bev = self.post_processor.merge_label(road_bev, lane_bev)

        gt_dict = {'static_bev': static_bev,
                   'dynamic_bev': dynamic_bev}

        selected_cav_processed.update({'gt': gt_dict})

        return selected_cav_processed

    def collate_batch(self, batch):
        """
        Customized collate function for pytorch dataloader during training
        for late fusion dataset.

        Parameters
        ----------
        batch : dict

        Returns
        -------
        batch : dict
            Reformatted batch.
        """
        if not self.train:
            assert len(batch) == 1

        output_dict = {'ego': {}}

        cam_rgb_all_batch = []
        cam_to_ego_all_batch = []
        cam_intrinsic_all_batch = []

        gt_static_all_batch = []
        gt_dynamic_all_batch = []

        transformation_matrix_all_batch = []
        aug_matrix_all_batch = [] 

        # loop all scenes
        for i in range(len(batch)):
            cur_scene_data = batch[i]

            cam_rgb_all_agents = []
            cam_to_ego_all_agents = []
            cam_intrinsic_all_agents = []

            gt_static_all_agents = []
            gt_dynamic_all_agents = []
            transformation_matrix_all_agents = []
            aug_matrix_all_agents = []

            # loop all agents
            for agent_id, _ in cur_scene_data.items():
                camera_data = cur_scene_data[agent_id]['camera']

                cam_rgb_cur_agent = []
                cam_to_ego_cur_agent = []
                cam_intrinsic_cur_agent = []

                # loop all cameras
                for camera_id, camera_content in camera_data.items():
                    cam_rgb_cur_agent.append(camera_content['data'])
                    cam_to_ego_cur_agent.append(camera_content['extrinsic'])
                    cam_intrinsic_cur_agent.append(camera_content['intrinsic'])

                # M, H, W, 3 -> M is the num of cameras
                cam_rgb_cur_agent = np.stack(cam_rgb_cur_agent)
                cam_to_ego_cur_agent = np.stack(cam_to_ego_cur_agent)
                cam_intrinsic_cur_agent = np.stack(cam_intrinsic_cur_agent)

                cam_rgb_all_agents.append(cam_rgb_cur_agent)
                cam_to_ego_all_agents.append(cam_to_ego_cur_agent)
                cam_intrinsic_all_agents.append(cam_intrinsic_cur_agent)

                # append groundtruth, H,W
                static_bev = cur_scene_data[agent_id]['gt']['static_bev']
                dynamic_bev = cur_scene_data[agent_id]['gt']['dynamic_bev']
                gt_static_all_agents.append(static_bev)
                gt_dynamic_all_agents.append(dynamic_bev)

                transformation_matrix = \
                    cur_scene_data[agent_id]['transformation_matrix']
                transformation_matrix_all_agents.append(transformation_matrix)

                if 'aug_matrix' in cur_scene_data[agent_id]:
                    aug_matrix_all_agents.append(cur_scene_data[agent_id]['aug_matrix'])

            # gather all data from different batches together,
            # (L,M,H,W,3) -> L is the num of agents
            cam_rgb_all_agents = \
                np.stack(cam_rgb_all_agents)
            cam_to_ego_all_agents = \
                np.stack(cam_to_ego_all_agents)
            cam_intrinsic_all_agents = \
                np.stack(cam_intrinsic_all_agents)

            # (L, H, W)
            gt_static_all_agents = np.stack(gt_static_all_agents)
            gt_dynamic_all_agents = np.stack(gt_dynamic_all_agents)

            # (L, 4, 4)
            transformation_matrix_all_agents = \
                np.stack(transformation_matrix_all_agents)

            # Append to batches
            cam_rgb_all_batch.append(cam_rgb_all_agents)
            cam_to_ego_all_batch.append(cam_to_ego_all_agents)
            cam_intrinsic_all_batch.append(cam_intrinsic_all_agents)
            gt_static_all_batch.append(gt_static_all_agents)
            gt_dynamic_all_batch.append(gt_dynamic_all_agents)
            transformation_matrix_all_batch.append(
                transformation_matrix_all_agents)

            if len(aug_matrix_all_agents) > 0:
                aug_matrix_all_batch.append(np.stack(aug_matrix_all_agents))
        # groundtruth gather (B,L,H,W)
        gt_static_all_batch = \
            torch.from_numpy(np.stack(gt_static_all_batch)).long()
        gt_dynamic_all_batch = \
            torch.from_numpy(np.stack(gt_dynamic_all_batch)).long()
        # input data gather (B,L,M,H,W,C)
        cam_rgb_all_batch = \
            torch.from_numpy(np.stack(cam_rgb_all_batch)).float()
        cam_to_ego_all_batch = \
            torch.from_numpy(np.stack(cam_to_ego_all_batch)).float()
        cam_intrinsic_all_batch = \
            torch.from_numpy(np.stack(cam_intrinsic_all_batch)).float()
        # (B,L,4,4)
        transformation_matrix_all_batch = \
            torch.from_numpy(np.stack(transformation_matrix_all_batch)).float()

        # convert numpy arrays to torch tensor
        output_dict['ego'].update({
            'inputs': cam_rgb_all_batch,
            'extrinsic': cam_to_ego_all_batch,
            'intrinsic': cam_intrinsic_all_batch,
            'gt_static': gt_static_all_batch,
            'gt_dynamic': gt_dynamic_all_batch,
            'transformation_matrix': transformation_matrix_all_batch
        })
        if len(aug_matrix_all_batch) > 0:
            output_dict['ego'].update({'aug_matrix': torch.from_numpy(np.stack(aug_matrix_all_batch)).float()})

        if self.fix_to_diffusion:
            target = self.params['model']['args']['target']
            if target == 'static':
                gt = self.convert_to_one_hot(gt_static_all_batch, dynamic=None, background_channel=self.background_channel)
            elif target == 'dynamic':
                gt = self.convert_to_one_hot(dynamic=gt_dynamic_all_batch, background_channel=self.background_channel)
            else:
                gt = self.convert_to_one_hot(gt_static_all_batch,
                                             gt_dynamic_all_batch, background_channel=self.background_channel)
            output_dict['ego'].update({'image': gt})

        return output_dict

    def post_process(self, batch_dict, output_dict):
        output_dict = self.post_processor.post_process(batch_dict,
                                                       output_dict)

        return output_dict
    
    def convert_to_one_hot(self, static=None, dynamic=None, background_channel=False):
        datas = []
        if dynamic != None:
            if len(dynamic.shape) == 4:
                dynamic = dynamic.squeeze(1)
            B, H, W = dynamic.shape
            dynamic_one_hot = torch.zeros(B, 1, H, W, dtype=torch.float)
            dynamic_one_hot[:, 0, :, :] = (dynamic == 1)
            datas.append(dynamic_one_hot)
        if static != None:
            if len(static.shape) == 4:
                static = rearrange(static, 'b l h w -> (b l) h w')
            B, H, W = static.shape
            lane_one_hot = torch.zeros(B, 1, H, W, dtype=torch.float)
            road_one_hot = torch.zeros(B, 1, H, W, dtype=torch.float)
            lane_one_hot[:, 0, :, :] = (static == 2) # static == 2 is lane
            road_one_hot[:, 0, :, :] = (static == 1) # static == 1 is road
            datas.append(lane_one_hot)
            datas.append(road_one_hot)
        if background_channel:
            background = (~(torch.stack(datas, dim=1).any(dim=1))).float()
            datas.append(background)
        one_hot = torch.cat(datas, dim=1)
        one_hot = rearrange(one_hot, 'b c h w -> b h w c')

        return one_hot
    
    def convert_to_label(self, sample):
        if len(sample.shape) == 3:
            sample = sample.unsqueeze(0)
        max_channel_indices = torch.argmax(sample, dim=1, keepdim=True)
        mapper = torch.tensor([2, 1, 0]) # 0 -> 1, 1 -> 2, 2 -> 0
        new_label = mapper[max_channel_indices] # [B, 1, H, W]
        new_label = new_label.squeeze(1) # [B, 1, H, W] -> [B, H, W]
        return new_label