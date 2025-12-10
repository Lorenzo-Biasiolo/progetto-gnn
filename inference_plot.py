from utils import remove_mismatch, construct_position_graph, normalize_coordinate, find_matches
from visualize import draw_minutiae, centralize_pos, vis_correspondence, vis_spanning_tree
import torch
from finetune_siamese import PPFNet_siamese
from test_siamese import load_data
import numpy as np


def inference_match(model, path1, path2, path_CNN_feature1, path_CNN_feature2, match_threshold, device):
    
    with torch.no_grad():
        pos1, ori1, minutiae_type1, CNN_feature1, batch_index1 = load_data(path1, path_CNN_feature1)
        pos2, ori2, minutiae_type2, CNN_feature2, batch_index2 = load_data(path2, path_CNN_feature2)

        match_scores= model.match_score(
            pos1.to(device), ori1.to(device),
            minutiae_type1.to(device), CNN_feature1.to(device),
            pos2.to(device), ori2.to(device),
            minutiae_type2.to(device), CNN_feature2.to(device),
            batch_index1.to(device), batch_index2.to(device)
        )
        return match_scores.item()


        
def plot_match(model, path1, path2, path_CNN_feature1, path_CNN_feature2, match_threshold, device):
    
    with torch.no_grad():
        pos1, ori1, minutiae_type1, CNN_feature1, batch_index1 = load_data(path1, path_CNN_feature1)
        pos2, ori2, minutiae_type2, CNN_feature2, batch_index2 = load_data(path2, path_CNN_feature2)

        scores= model.compute_correspondence(
            pos1.to(device), ori1.to(device),
            minutiae_type1.to(device), CNN_feature1.to(device),
            pos2.to(device), ori2.to(device),
            minutiae_type2.to(device), CNN_feature2.to(device),
            batch_index1.to(device), batch_index2.to(device)
        )
        scores = scores[0]

        sim_matrix = scores.detach().cpu().numpy()
        print("Similarity matrix shape:", sim_matrix.shape)
        np.save("similarity_matrix.npy", sim_matrix)

        mscores0, mscores1, indices0, indices1 = find_matches(scores, match_threshold)

        # 转换为numpy数组
        pos1 = pos1.cpu().numpy()[:, 0:2]
        pos2 = pos2.cpu().numpy()[:, 0:2]
        ori1 = ori1.cpu().numpy()[:, 0:2]
        ori2 = ori2.cpu().numpy()[:, 0:2]
        minu_type1 = minutiae_type1.cpu().numpy()[:, np.newaxis]
        minu_type2 = minutiae_type2.cpu().numpy()[:, np.newaxis]

        pos1, pos2 = centralize_pos(pos1), centralize_pos(pos2)

        match = []
        for i in range(indices0[0].shape[0]):
            if indices0[0][i] != -1 and mscores0[0][i] > match_threshold:
                match.append([i, indices0[0][i].item()])
        match = np.asarray(match)
        vis_correspondence(pos1, ori1, minu_type1, pos2, ori2, minu_type2, match)
        vis_spanning_tree(pos1, ori1, minu_type1, pos2, ori2, minu_type2, match)

        pos1_clean, pos2_clean, ori1_clean, ori2_clean, type1_clean, type2_clean = remove_mismatch(
            pos1, pos2, ori1, ori2, minu_type1, minu_type2, indices0, indices1
        )
        match_clean = np.repeat(np.arange(pos1_clean.shape[0])[:, np.newaxis], 2, axis=1)
        
        vis_correspondence(pos1_clean, ori1_clean, type1_clean, pos2_clean, ori2_clean, type2_clean, match_clean)
        vis_spanning_tree(pos1_clean, ori1_clean, type1_clean, pos2_clean, ori2_clean, type2_clean, match_clean)

if __name__ == "__main__":
    torch.cuda.empty_cache()
    MATCH_THRESHOLD = 0.5

    path_CNN_feature1 = ''
    path_CNN_feature2 = ''

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('Running on device: {}'.format(device))
    
    # 加载模型
    #model = PPFNet_siamese(batch_size=1).to(device)
    #model_ckpt = torch.load('./checkpoints_siamese/merged_model_average.pth')['minutiaeGraphNet']
    #model_dict = model.state_dict()
    #model_ckpt = {k: v for k, v in model_ckpt.items() if k in model_dict and v.size()==model_dict[k].size()}
    #model_dict.update(model_ckpt)
    #model.load_state_dict(model_ckpt,strict=True)
    
        # Carica il modello
    model = PPFNet_siamese(batch_size=1).to(device)

    ckpt_path = './checkpoints_siamese/pretrained.pth'   # <--- PROVA QUESTO
    print(f"Carico checkpoint da: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model_ckpt = ckpt['minutiaeGraphNet']

    model_dict = model.state_dict()
    model_ckpt_filtered = {
        k: v for k, v in model_ckpt.items()
        if k in model_dict and v.size() == model_dict[k].size()
    }
    model_dict.update(model_ckpt_filtered)
    model.load_state_dict(model_dict, strict=True)


    model.eval()


    path1 = './minutiae3D/train/yolo_extracted_numpy/PolyU/ctless/1_3.npy'
    path2 = './minutiae3D/train/yolo_extracted_numpy/PolyU/ctbase/1_5.npy'
    print(inference_match(model, path1, path2, path_CNN_feature1, path_CNN_feature2, MATCH_THRESHOLD, device))

    plot_match(model, path1, path2, path_CNN_feature1, path_CNN_feature2, MATCH_THRESHOLD, device)

    score = inference_match(model, path1, path2,
                            path_CNN_feature1, path_CNN_feature2,
                            MATCH_THRESHOLD, device)
    print(f"Match score tra\n  {path1}\n  {path2}\n  --> {score:.4f}")

    plot_match(model, path1, path2, path_CNN_feature1, path_CNN_feature2, MATCH_THRESHOLD, device)
