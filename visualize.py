'''
To visualize the pair-wise correspondence of matching pairs
'''
import matplotlib.pyplot as plt
import numpy as np
import cv2
from utils import construct_position_graph, normalize_coordinate


def visualize_points(pos, ori, edge_index=None, index=None):
    """Visualizza punti + orientazioni (3D e 2D) e, se disponibile, gli archi del grafo."""
    # ----- 3D -----
    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection='3d')
    for i in range(pos.shape[0]):
        src_x, src_y, src_z = pos[i][0], pos[i][1], pos[i][2]
        dst_x = pos[i][0] + ori[i][0] / 18
        dst_y = pos[i][1] + ori[i][1] / 18
        dst_z = pos[i][2] + ori[i][2] / 18
        ax.plot([src_x, dst_x], [src_y, dst_y], [src_z, dst_z],
                linewidth=1, color='green')

    if edge_index is not None:
        for (src, dst) in edge_index.t().tolist():
            src_p = pos[src].tolist()
            dst_p = pos[dst].tolist()
            ax.plot([src_p[0], dst_p[0]],
                    [src_p[1], dst_p[1]],
                    [src_p[2], dst_p[2]],
                    linewidth=0.7, color='black')

    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=18, c='red')
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-0.75, 0.75)
    ax.set_zlim(-0.75, 0.75)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    plt.show()

    # ----- 2D -----
    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes()
    for i in range(pos.shape[0]):
        src_x, src_y = pos[i][0], pos[i][1]
        dst_x = pos[i][0] + ori[i][0] / 18
        dst_y = pos[i][1] + ori[i][1] / 18
        ax.plot([src_x, dst_x], [src_y, dst_y],
                linewidth=1.75, color='green')

    if edge_index is not None:
        for (src, dst) in edge_index.t().tolist():
            src_p = pos[src].tolist()
            dst_p = pos[dst].tolist()
            ax.plot([src_p[0], dst_p[0]],
                    [src_p[1], dst_p[1]],
                    linewidth=0.7, color='grey')

    ax.scatter(pos[:, 0], pos[:, 1], s=30, c='red')
    plt.xlim(-2, 2)
    plt.ylim(-2, 2)
    plt.axis('equal')
    plt.axis('off')
    plt.show()


def centralize_pos(pos):
    pos = normalize_coordinate(pos)
    return (pos - np.mean(pos, axis=0)) / (np.abs(pos).max()) * 360 + 480


def draw_minutiae(img, pos, ori, minu_type,
                  offset_x=0,
                  line_color=(0, 0, 255),
                  circle_color=(0, 0, 255),
                  linewidth=1):
    """
    Disegna minutiae su img (BGR). line_color e circle_color sono BGR (default: rosso).
    """
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)

    if minu_type.ndim == 2:
        minu_type = minu_type.squeeze()
    minu_type = (minu_type > 0.5 * (minu_type.max() + minu_type.min())).astype(np.int32)

    for i in range(pos.shape[0]):
        minutiae_x = int(pos[i][1]) + offset_x
        minutiae_y = int(pos[i][0])
        minutiae_angle = np.arctan2(ori[i][0], ori[i][1])

        if abs(minu_type[i] - 0) < 1e-3:
            # ending
            img = cv2.line(
                img,
                (minutiae_x, minutiae_y),
                (minutiae_x + int(19 * np.cos(minutiae_angle)),
                 minutiae_y + int(19 * np.sin(minutiae_angle))),
                line_color,
                linewidth,
            )
            img = cv2.circle(img, (minutiae_x, minutiae_y), 6, circle_color, linewidth)

        elif abs(minu_type[i] - 1) < 1e-3:
            # bifurcation (due braccia)
            img = cv2.line(
                img,
                (minutiae_x, minutiae_y),
                (minutiae_x + int(19 * np.cos(minutiae_angle + 0.2)),
                 minutiae_y + int(19 * np.sin(minutiae_angle + 0.2))),
                line_color,
                linewidth,
            )
            img = cv2.line(
                img,
                (minutiae_x, minutiae_y),
                (minutiae_x + int(19 * np.cos(minutiae_angle - 0.2)),
                 minutiae_y + int(19 * np.sin(minutiae_angle - 0.2))),
                line_color,
                linewidth,
            )
            img = cv2.circle(img, (minutiae_x, minutiae_y), 6, circle_color, linewidth)
    return img


def vis_correspondence(pos1, ori1, minu_type1,
                       pos2, ori2, minu_type2,
                       match,
                       save_path=None,
                       title=None,
                       show=True):
    canvas = np.ones((960, 1920, 3)) * 255
    canvas = draw_minutiae(canvas, pos1, ori1, minu_type1, offset_x=0)
    canvas = draw_minutiae(canvas, pos2, ori2, minu_type2, offset_x=960)

    # linee blu tra minutiae corrispondenti
    for i in range(match.shape[0]):
        idx1 = int(match[i][0])
        idx2 = int(match[i][1])

        x1 = int(pos1[idx1][1])
        y1 = int(pos1[idx1][0])

        x2 = int(pos2[idx2][1]) + 960
        y2 = int(pos2[idx2][0])

        canvas = cv2.line(canvas, (x1, y1), (x2, y2), (255, 0, 0), 1)

    plt.figure(figsize=(12, 4))
    plt.imshow(canvas.astype(np.uint8))
    plt.axis("off")
    if title is not None:
        plt.title(title)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    if show:
        plt.show()
    else:
        plt.close()



def vis_spanning_tree(pos1, ori1, minu_type1,
                      pos2, ori2, minu_type2,
                      match,
                      save_path=None,
                      title=None,
                      show=True):
    # prendiamo solo le minutiae usate nel match
    pos_match1 = pos1[match[:, 0]]
    pos_match2 = pos2[match[:, 1]]

    nodes = list(range(pos_match1.shape[0]))
    # grafo di posizione sulle minutiae matchate (fingerprint 1)
    _, edge_list, _ = construct_position_graph(nodes, pos_match1)

    canvas = np.ones((960, 1920, 3)) * 255
    canvas = draw_minutiae(canvas, pos1, ori1, minu_type1, offset_x=0)
    canvas = draw_minutiae(canvas, pos2, ori2, minu_type2, offset_x=960)

    # archi verdi sul grafo spanning di entrambe le impronte
    for (u, v) in edge_list:
        # impronta 1
        x1_1 = int(pos_match1[u][1])
        y1_1 = int(pos_match1[u][0])
        x1_2 = int(pos_match1[v][1])
        y1_2 = int(pos_match1[v][0])

        # impronta 2 (shiftata di 960 px in x)
        x2_1 = int(pos_match2[u][1]) + 960
        y2_1 = int(pos_match2[u][0])
        x2_2 = int(pos_match2[v][1]) + 960
        y2_2 = int(pos_match2[v][0])

        canvas = cv2.line(canvas, (x1_1, y1_1), (x1_2, y1_2), (0, 255, 0), 2)
        canvas = cv2.line(canvas, (x2_1, y2_1), (x2_2, y2_2), (0, 255, 0), 2)

    plt.figure(figsize=(12, 4))
    plt.imshow(canvas.astype(np.uint8))
    plt.axis("off")
    if title is not None:
        plt.title(title)

    if save_path is not None:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)

    if show:
        plt.show()
    else:
        plt.close()
