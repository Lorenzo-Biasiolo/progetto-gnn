from torch.utils.data import Dataset
import numpy as np
import random
import torch
import os
from utils import normalize_coordinate
from torch.utils.data import DataLoader
from visualize import vis_spanning_tree


def self_augment(pos3d,ori3d,minu_type,CNN_feature):
    '''
    load one minutiae template and then remove some minutiae points and add some minutiae points as noise
    and produce matching pairs to make self-augmentation
    '''
    assert pos3d.shape[0]>0 

    new_pos3d1 = np.zeros((pos3d.shape[0], 4))
    new_pos3d1[:,3] = np.arange(pos3d.shape[0])+1
    new_pos3d1[:,0:3] = pos3d

    new_pos3d2 = np.zeros((pos3d.shape[0], 4)) # shuffle the minutiae template2
    shuffle = np.random.permutation(pos3d.shape[0])+1
    new_pos3d2[:,3] = shuffle
    new_pos3d2[:,0:3] = pos3d[shuffle-1,:]
    new_ori3d2 = ori3d[shuffle-1,:]
    minu_type2 = minu_type[shuffle-1]
    CNN_feature2 = CNN_feature[shuffle-1]

    match_data = np.stack((shuffle-1,np.arange(pos3d.shape[0]))).T

    delete_num_upper_bound = int(pos3d.shape[0]/3)

    while True: # randomly delete the minutiae points, if the number of remained minutiae pairs is larger than 3, break the loop
        num_of_delete_rows1 = np.random.randint(0,delete_num_upper_bound)
        delete_indices1 = np.random.choice(pos3d.shape[0],num_of_delete_rows1,replace=False)
        pos3d1 = np.delete(new_pos3d1,(delete_indices1),axis=0)
        
        num_of_delete_rows2 = np.random.randint(0,delete_num_upper_bound)
        delete_indices2 = np.random.choice(pos3d.shape[0],num_of_delete_rows2,replace=False)
        pos3d2 = np.delete(new_pos3d2,(delete_indices2),axis=0)
        
        remained_match1 = (pos3d1[:,3][pos3d1[:,3]>0]).astype(np.uint8)
        remained_match2 = (pos3d2[:,3][pos3d2[:,3]>0]).astype(np.uint8)

        remained_match_pair = np.intersect1d(remained_match1,remained_match2)
        remained_match_pair = np.array([[np.where(pos3d1[:,3]==remained_match_pair[i])[0][0],np.where(pos3d2[:,3]==remained_match_pair[i])[0][0]] for i in range(remained_match_pair.shape[0])])
        
        if remained_match_pair.shape[0]>5:
            pos3d1 = pos3d1[:,0:3]
            ori3d1 = np.delete(ori3d,(delete_indices1),axis=0)
            minu_type1 = np.delete(minu_type,(delete_indices1),axis=0)
            CNN_feature1 = np.delete(CNN_feature,(delete_indices1),axis=0)
            pos3d2 = pos3d2[:,0:3]
            ori3d2 = np.delete(new_ori3d2,(delete_indices2),axis=0)
            minu_type2 = np.delete(minu_type2,(delete_indices2),axis=0)
            CNN_feature2 = np.delete(CNN_feature2,(delete_indices2),axis=0)

            break

    return pos3d1,pos3d2,ori3d1,ori3d2,minu_type1,minu_type2,CNN_feature1,CNN_feature2,remained_match_pair


class OurDataset(Dataset):
    def __init__(self, match_data_path, minutiae_data_path,CNN_feature_path,PROB_SELF_AUGMENT,PROB_GENUINE, augment=False):
        self.match_data_path = match_data_path
        self.minutiae_data_path = minutiae_data_path
        self.CNN_feature_path = CNN_feature_path

        self.match_dirs = []
        for root, dirs, files in os.walk(self.match_data_path):
            self.match_dirs.extend([os.path.join(root, f) for f in files if f.endswith('.npy') and len(f.split('_')) == 3])

        self.minutiae_dirs = []
        for root, dirs, files in os.walk(self.minutiae_data_path):
            self.minutiae_dirs.extend([os.path.join(root, f) for f in files if f.endswith('.npy') and len(f.split('_')) == 2])

        self.augment = augment
        self.PROB_SELF_AUGMENT = PROB_SELF_AUGMENT # use self augmentation to acquire matching pairs
        self.PROB_GENUINE = PROB_GENUINE # load the matching pair ground truth from database
        assert (self.PROB_SELF_AUGMENT + self.PROB_GENUINE)<=1, "the sum of PROB_SELF_AUGMENT and PROB_GENUINE should <=1"

    def __getitem__(self, index):
        mode = np.random.rand()
        if mode < self.PROB_SELF_AUGMENT:
            return self.get_self_augmented_pairs()

        elif mode < self.PROB_SELF_AUGMENT + self.PROB_GENUINE:
            return self.load_genuine_pairs()

        else:
            return self.load_imposter_pairs()

    def __len__(self):
        return sum([len(files) for _, _, files in os.walk(self.match_data_path)])
    
    def get_self_augmented_pairs(self):
        while True:
            rand_dir = random.choice(self.minutiae_dirs)
            load_minu = np.load(rand_dir)
            if load_minu.shape[0]>10:
                break

        pos3d, ori3d, minu_type, CNN_feature = self.process_minutiae(load_minu, rand_dir)

        pos3d1, pos3d2, ori3d1, ori3d2, minu_type1, minu_type2, CNN_feature1, CNN_feature2, remained_match_pair = \
            self_augment(pos3d, ori3d, minu_type, CNN_feature)

        if self.augment:
            R1, R2 = self.generate_random_rotate_Mat(), self.generate_random_rotate_Mat()
            pos3d1, ori3d1 = self.transform_and_normalize(pos3d1, ori3d1, R1)
            pos3d2, ori3d2 = self.transform_and_normalize(pos3d2, ori3d2, R2)

        # add noise and normalize to the 1 and 2 minutiae templates
        pos3d1, ori3d1 = self.add_noise_and_normalize(pos3d1, ori3d1)
        pos3d2, ori3d2 = self.add_noise_and_normalize(pos3d2, ori3d2)

        # vis_spanning_tree(pos3d1,ori3d1,minu_type1,pos3d2,ori3d2,minu_type2,remained_match_pair)

        pos3d1, pos3d2 = self.normalize_coord(pos3d1), self.normalize_coord(pos3d2)
        minu_type1, minu_type2 = (minu_type1-1.5)/2.5, (minu_type2-1.5)/2.5

        return tuple(torch.from_numpy(arr.astype(np.float32)) for arr in [pos3d1, pos3d2, ori3d1, ori3d2, minu_type1, minu_type2, CNN_feature1, CNN_feature2, remained_match_pair])

    def load_imposter_pairs(self):
        while True:
            rand_dir1 = random.choice(self.minutiae_dirs)
            idx1 = int(os.path.basename(rand_dir1).split('_')[0])
            dataset_name1 = rand_dir1.split(os.sep)[-3]
            load_minu1 = np.load(rand_dir1)
            if load_minu1.shape[0]>4:
                break

        while True:
            rand_dir2 = random.choice(self.minutiae_dirs)
            idx2 = int(os.path.basename(rand_dir2).split('_')[0])
            dataset_name2 = rand_dir2.split(os.sep)[-3]
            if (dataset_name1!=dataset_name2) or (idx1 != idx2):
                load_minu2 = np.load(rand_dir2)
                if load_minu2.shape[0]>4:
                    break
        
        pos3d1, ori3d1, minu_type1, CNN_feature1 = self.process_minutiae(load_minu1, rand_dir1)
        pos3d2, ori3d2, minu_type2, CNN_feature2 = self.process_minutiae(load_minu2, rand_dir2)

        match_data = np.ones((1,2))*(-1) # we use -1 to represent imposter matching pair

        # vis_spanning_tree(pos3d1,ori3d1,minu_type1,pos3d2,ori3d2,minu_type2,match_data)

        pos3d1, pos3d2 = self.normalize_coord(pos3d1), self.normalize_coord(pos3d2)
        minu_type1, minu_type2 = (minu_type1-1.5)/2.5, (minu_type2-1.5)/2.5

        return tuple(torch.from_numpy(arr.astype(np.float32)) for arr in [pos3d1, pos3d2, ori3d1, ori3d2, minu_type1, minu_type2, CNN_feature1, CNN_feature2, match_data])

    def load_genuine_pairs(self):
        rand_dir = random.choice(self.match_dirs)
        dir_parts = rand_dir.split(os.sep)

        dataset_name = dir_parts[-3]
        match_type = dir_parts[-2]

        # Split the filename to get class_label, idx1, and idx2
        filename = os.path.basename(rand_dir)
        file_parts = filename.split('_')
        class_label, idx1, idx2 = int(file_parts[0]), int(file_parts[1]), int(file_parts[2].split('.')[0])

        path_minutiae1 = self.minutiae_data_path + dataset_name + '/ctless/' + str(class_label) + '_' + str(idx1) +'.npy'
        if match_type == 'cl2cl':
            path_minutiae2 = self.minutiae_data_path + dataset_name + '/ctless/' + str(class_label) + '_' + str(idx2) +'.npy'
        elif match_type == 'cl2cb':
            path_minutiae2 = self.minutiae_data_path + dataset_name + '/ctbase/' + str(class_label) + '_' + str(idx2) +'.npy'

        load_minu1, load_minu2 = np.load(path_minutiae1), np.load(path_minutiae2)

        pos3d1, ori3d1, minu_type1, CNN_feature1 = self.process_minutiae(load_minu1, path_minutiae1)
        pos3d2, ori3d2, minu_type2, CNN_feature2 = self.process_minutiae(load_minu2, path_minutiae2)

        match_data = np.load(rand_dir)

        if self.augment:
            if np.random.normal()<0: # the probability to augment the data is 50%
                R1, R2 = self.generate_random_rotate_Mat(), self.generate_random_rotate_Mat()
                pos3d1, ori3d1 = self.transform_and_normalize(pos3d1, ori3d1, R1)
                pos3d2, ori3d2 = self.transform_and_normalize(pos3d2, ori3d2, R2)
            
        if np.random.normal()<0: 
            pos3d1, ori3d1 = self.add_noise_and_normalize(pos3d1, ori3d1)
        if np.random.normal()<0:
            pos3d2, ori3d2 = self.add_noise_and_normalize(pos3d2, ori3d2)

        # vis_spanning_tree(pos3d1,ori3d1,minu_type1,pos3d2,ori3d2,minu_type2,match_data)

        pos3d1, pos3d2 = self.normalize_coord(pos3d1), self.normalize_coord(pos3d2)
        minu_type1, minu_type2 = (minu_type1-1.5)/2.5, (minu_type2-1.5)/2.5

        return tuple(torch.from_numpy(arr.astype(np.float32)) for arr in [pos3d1, pos3d2, ori3d1, ori3d2, minu_type1, minu_type2, CNN_feature1, CNN_feature2, match_data])

    def process_minutiae(self, load_minu, dir):
        # if the load_minu's shape is N*5, that means the column 0,1 represent 2D position, column 2,3 represent 2D orientation, column 4 represent minutiae type.
        # if the load_minu's shape is N*7, that means the column 0,1,2 represent 3D position, column 3,4,5 represent 3D orientation, column 6 represent minutiae type.
        if load_minu.shape[1] == 5:
            data_minu = np.zeros((load_minu.shape[0], 7)) 
            data_minu[:, 0:2] = load_minu[:, 0:2]
            data_minu[:, 3:5] = load_minu[:, 2:4]
            pos3d = data_minu[:, 0:3]
            ori3d = data_minu[:, 3:6]
            minu_type = load_minu[:, 4]
        elif load_minu.shape[1] == 7:
            pos3d = load_minu[:, 0:3]
            ori3d = load_minu[:, 3:6]
            minu_type = load_minu[:, 6]

        if self.CNN_feature_path:
            CNN_feature = np.load(dir.replace('yolo_extracted_numpy', 'CNN_feature'))
        else:
            CNN_feature = np.zeros((load_minu.shape[0],128))
        return pos3d, ori3d, minu_type, CNN_feature

    def add_noise_and_normalize(self, pos, ori):
        # generate locational noise
        noise_pos = (np.random.rand(*pos.shape) - 0.5) * 6
        noise_pos[:, 2] = 0  # don't change z depth
        
        # generate directional noise
        noise_ori = (np.random.rand(*ori.shape) - 0.5) / 5
        noise_ori[:, 2] = 0  # don't change the direction in z axia
        
        pos_noisy = pos + noise_pos
        ori_noisy = ori + noise_ori
        
        ori_normalized = self.normalize_orientation(ori_noisy)
        
        return pos_noisy, ori_normalized
    
    def transform_and_normalize(self, pos, ori, R):
        pos_transformed = np.dot(pos, R)
        ori_transformed = np.dot(ori, R)
        
        pos_transformed[:, 2] = 0
        ori_transformed[:, 2] = 0
        
        ori_normalized = self.normalize_orientation(ori_transformed)
        
        return pos_transformed, ori_normalized
    
    def normalize_orientation(self, ori):
        # normalize the 3D direction
        norm = np.linalg.norm(ori, axis=1)
        norm_stacked = np.stack((norm, norm, norm), axis=1)
        ori_normalized = ori / norm_stacked
        return ori_normalized

    def generate_random_rotate_Mat(self):
        theta_x, theta_y, theta_z = (np.random.rand()-0.5)*0.6,(np.random.rand()-0.5)*0.6,(np.random.rand()-0.5)*2
        R_x = np.array([[1,0,0],[0,np.cos(theta_x),-np.sin(theta_x)],[0,np.sin(theta_x),np.cos(theta_x)]],dtype=np.float32)
        R_y = np.array([[np.cos(theta_y),0,np.sin(theta_y)],[0,1,0],[-np.sin(theta_y),0,np.cos(theta_y)]],dtype=np.float32)
        R_z = np.array([[np.cos(theta_z),-np.sin(theta_z),0],[np.sin(theta_z),np.cos(theta_z),0],[0,0,1]],dtype=np.float32)
        R = np.dot(np.dot(R_x,R_y),R_z)
        return R

    def normalize_coord(self,mat):
        random_rescale_ratio = 1 + np.random.randn()/8
        res = random_rescale_ratio*normalize_coordinate(mat)
        return res
    

def collate_wrapper(batch):
    position3d_combined1 = torch.concatenate([batch[i][0] for i in range(len(batch))])
    orientation3d_combined1 = torch.concatenate([batch[i][2] for i in range(len(batch))])
    minutiae_type_combined1 = torch.concatenate([batch[i][4] for i in range(len(batch))])
    CNN_feature_combined1 = torch.concatenate([batch[i][6] for i in range(len(batch))])
    position3d_combined2 = torch.concatenate([batch[i][1] for i in range(len(batch))])
    orientation3d_combined2 = torch.concatenate([batch[i][3] for i in range(len(batch))])
    minutiae_type_combined2 = torch.concatenate([batch[i][5] for i in range(len(batch))])
    CNN_feature_combined2 = torch.concatenate([batch[i][7] for i in range(len(batch))])
    match_data_combined = [batch[i][8] for i in range(len(batch))]
    graph_batch_combined1 = torch.concatenate([torch.ones(batch[i][0].shape[0],)*i for i in range(len(batch))]).long()
    graph_batch_combined2 = torch.concatenate([torch.ones(batch[i][1].shape[0],)*i for i in range(len(batch))]).long()
    return position3d_combined1,position3d_combined2, orientation3d_combined1,orientation3d_combined2, minutiae_type_combined1,minutiae_type_combined2,CNN_feature_combined1,CNN_feature_combined2,match_data_combined, graph_batch_combined1, graph_batch_combined2


if __name__ == '__main__':
    from tqdm import tqdm
    dataset = OurDataset(match_data_path='./minutiae3D/all_data/corr_numpy/',minutiae_data_path='./minutiae3D/all_data/yolo_extracted_numpy/',CNN_feature_path='./minutiae3D/all_data/CNN_feature/',PROB_SELF_AUGMENT=0.25,PROB_GENUINE=0.65,augment=True) # './minutiae3D/minutiae_features_test/'
    # a, b = dataset[0][0], dataset[0][1]
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate_wrapper,num_workers=0) # num_workers=8

    temp1 = []
    temp2 = []
    temp3 = []
    i = 0
    for sample in tqdm(loader):
        temp1.append(sample[0].shape[0])
        temp2.append(sample[1].shape[0])
        temp3.append(sample[8][0].shape[0])
    print(max(temp1),min(temp1))
    print(max(temp2),min(temp2))
    print(max(temp3),min(temp3))
    