import torch
import numpy as np
from utils import remove_mismatch, construct_position_graph, normalize_coordinate, find_matches
from visualize import draw_minutiae, centralize_pos, vis_correspondence, vis_spanning_tree
import cv2
from finetune_siamese import PPFNet_siamese

def load_data(path_minutiae,path_CNN_feature):
    load_minu = np.load(path_minutiae)

    '''
    测试的时候 如果输入的minutiae template超过90个node, 这种情况在training中是没见过的 所以我们把点数random sample到90以下再推理测试
    '''
    if load_minu.shape[0] > 90: 
        random_indices = np.random.choice(load_minu.shape[0], size=90, replace=False)
        load_minu = load_minu[random_indices, :]

    # if the load_minu's shape is N*5, that means the column 0,1 represent 2D position, column 2,3 represent 2D orientation, column 4 represent minutiae type.
    # if the load_minu's shape is N*7, that means the column 0,1,2 represent 3D position, column 3,4,5 represent 3D orientation, column 6 represent minutiae type.
    if load_minu.shape[1] == 5:
        data_minu = np.zeros((load_minu.shape[0],7))
        data_minu[:, 0:2] = load_minu[:, 0:2]
        data_minu[:, 3:5] = load_minu[:, 2:4]
        position3d_minu = data_minu[:,0:3]
        orientation3d_minu = data_minu[:,3:6]
        minutiae_type_minu = load_minu[:,4]
    elif load_minu.shape[1] == 7:
        position3d_minu = load_minu[:,0:3]
        orientation3d_minu = load_minu[:,3:6]
        minutiae_type_minu = load_minu[:,6]

    position3d_minu = normalize_coordinate(position3d_minu) 
    minutiae_type_minu = (minutiae_type_minu-1.5)/2.5
    try:
        CNN_feature = np.load(path_CNN_feature)
    except:
        CNN_feature = np.zeros((load_minu.shape[0],128))
       
    return torch.from_numpy(position3d_minu.astype(np.float32)),torch.from_numpy(orientation3d_minu.astype(np.float32)), \
            torch.from_numpy(minutiae_type_minu.astype(np.float32)),torch.from_numpy(CNN_feature.astype(np.float32)), torch.zeros(position3d_minu.shape[0],).long()
# ------------------------------------------------------------------------
# 批量推理函数：输入一组 path1 列表和 path2 列表,一次性算出一批 match score
# ------------------------------------------------------------------------
def inference_match_batch(model,
                          list_path1, list_path2,
                          path_CNN_feature1, path_CNN_feature2,
                          device):
    pos1_list, ori1_list, type1_list, feat1_list, bi1_list = [], [], [], [], []
    pos2_list, ori2_list, type2_list, feat2_list, bi2_list = [], [], [], [], []
    batch_size = len(list_path1)

    # 1) 先读数据并打上 batch_index
    for b in range(batch_size):
        p1, o1, t1, f1, _ = load_data(list_path1[b], path_CNN_feature1)
        p2, o2, t2, f2, _ = load_data(list_path2[b], path_CNN_feature2)
        pos1_list.append(p1); ori1_list.append(o1); type1_list.append(t1); feat1_list.append(f1)
        pos2_list.append(p2); ori2_list.append(o2); type2_list.append(t2); feat2_list.append(f2)
        # 这里的 batch_index,就是告诉模型这个点属于第 b 个样本
        bi1_list.append(torch.full((p1.size(0),), b, dtype=torch.long))
        bi2_list.append(torch.full((p2.size(0),), b, dtype=torch.long))

    # 2) 拼接到一起送到 GPU
    big_pos1 = torch.cat(pos1_list, dim=0).to(device)
    big_ori1 = torch.cat(ori1_list, dim=0).to(device)
    big_type1 = torch.cat(type1_list, dim=0).to(device)
    big_feat1 = torch.cat(feat1_list, dim=0).to(device)
    big_bi1  = torch.cat(bi1_list,  dim=0).to(device)

    big_pos2 = torch.cat(pos2_list, dim=0).to(device)
    big_ori2 = torch.cat(ori2_list, dim=0).to(device)
    big_type2 = torch.cat(type2_list, dim=0).to(device)
    big_feat2 = torch.cat(feat2_list, dim=0).to(device)
    big_bi2  = torch.cat(bi2_list,  dim=0).to(device)

    with torch.no_grad():
        scores = model.match_score(
            big_pos1, big_ori1, big_type1, big_feat1,
            big_pos2, big_ori2, big_type2, big_feat2,
            big_bi1,  big_bi2
        )
    # 返回一个 shape=[batch_size] 的 tensor
    return scores.cpu().numpy()


# ------------------------------------------------------------------------
# 改写后的 compute 函数：先把所有要比对的对生成 list,再按 batch_size 分批
# ------------------------------------------------------------------------
def compute_batch(model,
                  path_CNN_feature1, path_CNN_feature2,
                  device,
                  batch_size=32):
    # 1) 先把所有要比对的索引和路径扫一遍,存在一个大列表 all_pairs
    all_pairs = []  # (idx1, num1, idx2, num2, path1, path2)
    for idx1 in range(1, 121):
        for num1 in range(1, 11):
            for idx2 in range(idx1, 121):
                for num2 in range(1, 11):
                    # if (idx1 == idx2 and num2 > num1) or (idx2 > idx1 and num1==1 and num2==1):
                    if (idx1 == idx2 and num2 > num1) or (idx2 > idx1):
                        p1 = f'minutiae3D/test/yolo_extracted_numpy/CFPose/ctless/{idx1}_{num1}.npy'
                        p2 = f'minutiae3D/test/yolo_extracted_numpy/CFPose/ctless/{idx2}_{num2}.npy'
                        all_pairs.append((idx1, num1, idx2, num2, p1, p2))
    N = len(all_pairs)
    print(f"Total pairs: {N}")

    # 2) 准备结果 array
    results = np.zeros((N, 5), dtype=np.float32)

    # 3) 分批推理
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        batch_info = all_pairs[start:end]
        paths1 = [x[4] for x in batch_info]
        paths2 = [x[5] for x in batch_info]

        scores = inference_match_batch(
            model, paths1, paths2,
            path_CNN_feature1, path_CNN_feature2,
            device
        )  # shape = [end-start]

        # 把 idx1, num1, idx2, num2, score 写回 results
        for i, (idx1, num1, idx2, num2, _, _) in enumerate(batch_info):
            results[start + i] = (idx1, num1, idx2, num2, scores[i])

        print(f"Processed {start} ~ {end-1}")

    return results


# ------------------------------------------------------------------------
# 主流程中调用
# ------------------------------------------------------------------------
if __name__ == "__main__":
    torch.cuda.empty_cache()
    BATCH_SIZE = 64
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print("Running on", device)

    # 载入模型...
    model = PPFNet_siamese(batch_size=BATCH_SIZE).to(device)
    ckpt = torch.load('./checkpoints_siamese/merged_model_average.pth')['minutiaeGraphNet']
    sd   = model.state_dict()
    ckpt= {k:v for k,v in ckpt.items() if k in sd and v.size()==sd[k].size()}
    sd.update(ckpt)
    model.load_state_dict(sd)
    model.eval()

    # 如果你有专门的 CNN feature 路径,就填这里；否则留空即可
    path_CNN_feature1 = ''
    path_CNN_feature2 = ''

    # 批量推理
    results = compute_batch(
        model,
        path_CNN_feature1, path_CNN_feature2,
        device,
        batch_size=BATCH_SIZE  # 根据显存可调
    )

    # 存文件
    np.savetxt('CFPose.csv',
               results,
               delimiter=',',
               fmt=['%d','%d','%d','%d','%.6f'])
