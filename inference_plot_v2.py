import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

from utils import remove_mismatch, construct_position_graph, find_matches
from visualize import centralize_pos, draw_minutiae, vis_correspondence, vis_spanning_tree
from finetune_siamese import PPFNet_siamese
from test_siamese import load_data


def save_similarity_heatmap(sim_matrix_2d, out_path, title=None):
    """Salva la heatmap della matrice di similarità (2D)."""
    plt.figure(figsize=(8, 6))
    plt.imshow(sim_matrix_2d, cmap="viridis", aspect="auto")
    plt.colorbar(label="Similarity")
    plt.xlabel("Minutiae of fingerprint 2")
    plt.ylabel("Minutiae of fingerprint 1")
    if title is not None:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_similarity(sim_matrix, out_dir, exp_name):
    """Salva matrice di similarità in .npy, .csv, .txt + heatmap."""
    os.makedirs(out_dir, exist_ok=True)

    # Se è 3D (1, N, M) → schiacciala a 2D (N, M) per CSV/TXT/heatmap
    if sim_matrix.ndim == 3 and sim_matrix.shape[0] == 1:
        sim_matrix_2d = sim_matrix[0]
    else:
        sim_matrix_2d = sim_matrix

    npy_path = os.path.join(out_dir, f"{exp_name}_similarity_matrix.npy")
    csv_path = os.path.join(out_dir, f"{exp_name}_similarity_matrix.csv")
    txt_path = os.path.join(out_dir, f"{exp_name}_similarity_matrix.txt")
    heatmap_path = os.path.join(out_dir, f"{exp_name}_similarity_heatmap.png")

    # 1) .npy con la matrice originale (anche 3D, se serve)
    np.save(npy_path, sim_matrix)

    # 2) .csv / .txt con la matrice 2D leggibile
    np.savetxt(csv_path, sim_matrix_2d, delimiter=",")
    np.savetxt(txt_path, sim_matrix_2d, fmt="%.6f")

    # 3) Heatmap per il report
    save_similarity_heatmap(
        sim_matrix_2d,
        heatmap_path,
        title=f"{exp_name} similarity matrix",
    )

    print(f"[{exp_name}] Saved similarity matrix to:")
    print("  ", npy_path)
    print("  ", csv_path)
    print("  ", txt_path)
    print("  ", heatmap_path)


def draw_graph_edges(pos, ori, minu_type, title, out_path):
    """
    Disegna le minutiae + archi del grafo (MST approx) su una singola impronta.
    """
    # canvas 960x960 come le altre visualizzazioni
    canvas = np.ones((960, 960, 3), dtype=np.uint8) * 255
    canvas = draw_minutiae(canvas, pos, ori, minu_type, offset_x=0)

    # nodi 0..N-1
    nodes = list(range(pos.shape[0]))
    _, edge_list, _ = construct_position_graph(nodes, pos)

    # colore degli archi: rosso (BGR, perché usiamo OpenCV)
    edge_color = (0, 0, 255)

    # disegna archi
    for (u, v) in edge_list:
        x1, y1 = int(pos[u][1]), int(pos[u][0])
        x2, y2 = int(pos[v][1]), int(pos[v][0])
        canvas = cv2.line(canvas, (x1, y1), (x2, y2), edge_color, 1)

    plt.figure(figsize=(6, 6))
    # convertiamo da BGR a RGB per mostrarlo correttamente con matplotlib
    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    plt.imshow(canvas_rgb)
    plt.axis("off")
    plt.title(title)
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()


def inference_match(model, path1, path2, path_CNN_feature1, path_CNN_feature2, device):
    """Ritorna lo score di match (scalare)."""
    with torch.no_grad():
        pos1, ori1, minutiae_type1, CNN_feature1, batch_index1 = load_data(path1, path_CNN_feature1)
        pos2, ori2, minutiae_type2, CNN_feature2, batch_index2 = load_data(path2, path_CNN_feature2)

        match_scores = model.match_score(
            pos1.to(device), ori1.to(device),
            minutiae_type1.to(device), CNN_feature1.to(device),
            pos2.to(device), ori2.to(device),
            minutiae_type2.to(device), CNN_feature2.to(device),
            batch_index1.to(device), batch_index2.to(device),
        )
        return match_scores.item()


def run_experiment(model, path1, path2, device, match_threshold, out_dir, exp_name):
    """Un esperimento: calcola score, matrice, figure grafo + corrispondenze."""
    path_CNN_feature1 = ""
    path_CNN_feature2 = ""

    # ---- SCORE ----
    score = inference_match(model, path1, path2, path_CNN_feature1, path_CNN_feature2, device)
    print(f"\n[{exp_name}] Match score tra\n  {path1}\n  {path2}\n  --> {score:.4f}")

    with torch.no_grad():
        pos1, ori1, minutiae_type1, CNN_feature1, batch_index1 = load_data(path1, path_CNN_feature1)
        pos2, ori2, minutiae_type2, CNN_feature2, batch_index2 = load_data(path2, path_CNN_feature2)

        # ---- MATRICE DI SIMILARITÀ ----
        scores = model.compute_correspondence(
            pos1.to(device), ori1.to(device),
            minutiae_type1.to(device), CNN_feature1.to(device),
            pos2.to(device), ori2.to(device),
            minutiae_type2.to(device), CNN_feature2.to(device),
            batch_index1.to(device), batch_index2.to(device),
        )
        scores = scores[0]
        sim_matrix = scores.detach().cpu().numpy()
        print(f"[{exp_name}] Similarity matrix shape: {sim_matrix.shape}")
        save_similarity(sim_matrix, out_dir, exp_name)

        # ---- MATCHES TRA LE DUE IMPRONTE ----
        mscores0, mscores1, indices0, indices1 = find_matches(scores, match_threshold)

        pos1_np = pos1.cpu().numpy()[:, 0:2]
        pos2_np = pos2.cpu().numpy()[:, 0:2]
        ori1_np = ori1.cpu().numpy()[:, 0:2]
        ori2_np = ori2.cpu().numpy()[:, 0:2]
        minu_type1 = minutiae_type1.cpu().numpy()[:, np.newaxis]
        minu_type2 = minutiae_type2.cpu().numpy()[:, np.newaxis]

        pos1_np, pos2_np = centralize_pos(pos1_np), centralize_pos(pos2_np)

        # ---- GRAFO SU OGNI IMPRONTA (archi GNN approx) ----
        draw_graph_edges(
            pos1_np, ori1_np, minu_type1,
            title=f"{exp_name} - graph on fingerprint 1",
            out_path=os.path.join(out_dir, f"{exp_name}_graph_f1.png"),
        )
        draw_graph_edges(
            pos2_np, ori2_np, minu_type2,
            title=f"{exp_name} - graph on fingerprint 2",
            out_path=os.path.join(out_dir, f"{exp_name}_graph_f2.png"),
        )

        # ---- CORRISPONDENZE TRA LE DUE IMPRONTE (come prima) ----
        match = []
        for i in range(indices0[0].shape[0]):
            if indices0[0][i] != -1 and mscores0[0][i] > match_threshold:
                match.append([i, indices0[0][i].item()])
        match = np.asarray(match)

        vis_correspondence(
            pos1_np, ori1_np, minu_type1,
            pos2_np, ori2_np, minu_type2,
            match,
        )
        vis_spanning_tree(
            pos1_np, ori1_np, minu_type1,
            pos2_np, ori2_np, minu_type2,
            match,
        )


if __name__ == "__main__":
    MATCH_THRESHOLD = 0.5
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Running on device:", device)

    out_dir = "./figure"
    os.makedirs(out_dir, exist_ok=True)
    print("Output dir:", os.path.abspath(out_dir))

    # ---- CARICA MODELLO ----
    model = PPFNet_siamese(batch_size=1).to(device)
    ckpt_path = "./checkpoints_siamese/pretrained.pth"
    print(f"Carico checkpoint da: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model_ckpt = ckpt["minutiaeGraphNet"]
    model_dict = model.state_dict()
    model_ckpt_filtered = {
        k: v for k, v in model_ckpt.items()
        if k in model_dict and v.size() == model_dict[k].size()
    }
    model_dict.update(model_ckpt_filtered)
    model.load_state_dict(model_dict, strict=True)
    model.eval()

    # --------------------------
    # PROVA 1: GENUINE (stesso dito)
    # --------------------------
    path1_g = "./minutiae3D/train/yolo_extracted_numpy/PolyU/ctless/1_3.npy"
    path2_g = "./minutiae3D/train/yolo_extracted_numpy/PolyU/ctbase/1_5.npy"
    run_experiment(model, path1_g, path2_g, device, MATCH_THRESHOLD, out_dir, exp_name="genuine")

    # --------------------------
    # PROVA 2: IMPOSTER (dito diverso)
    # Cambia questi path con due file che sai essere di ID diverso.
    # --------------------------
    path1_i = "./minutiae3D/train/yolo_extracted_numpy/PolyU/ctless/1_3.npy"
    path2_i = "./minutiae3D/train/yolo_extracted_numpy/PolyU/ctbase/2_5.npy"  # <-- cambialo se non esiste / non è davvero diverso

    if os.path.exists(path1_i) and os.path.exists(path2_i):
        run_experiment(model, path1_i, path2_i, device, MATCH_THRESHOLD, out_dir, exp_name="imposter")
    else:
        print("\n[ATTENZIONE] I path per l'imposter non esistono.")
        print("Modifica path1_i e path2_i con una coppia di dita diverse.")
