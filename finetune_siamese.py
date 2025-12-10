import torch
from minutiaeDataset import OurDataset, collate_wrapper
import numpy as np
import random
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch_geometric.nn import global_max_pool
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torch import nn
from model import log_optimal_transport
from torch_cluster import knn_graph, radius_graph
from torch.nn import Sequential, Linear, ReLU
from utils import PPFConv
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torch_geometric.nn import SAGEConv
from copy import deepcopy
from torch.nn.utils.rnn import pad_sequence

def pad_for_graph(input_list,MAX_LEN_PAD = 120):
    '''
    if the longest length of list in the input_list is smaller than MAX_LEN_PAD, then we
    pad all the lists in the input_list to MAX_LEN_PAD.
    '''
    input_list = pad_sequence(input_list,batch_first=True).permute(0,2,1)
    if input_list.size(2) < MAX_LEN_PAD:
        input_list = torch.nn.functional.pad(input_list, (0, MAX_LEN_PAD - input_list.size(2)), value=0)
    return input_list


def restore_original_shape(padded_tensor,lengths):
    """
    把 [B, C, max_len] 的 padding 张量还原成
    [sum(lengths), C] ,且顺序与原先 x（即 batch 向量里
    0 → 1 → … → B-1 的节点顺序）完全一致。

    Args
    ----
    padded_tensor : Tensor, shape = [B, C, max_seq_len]
    lengths       : list/int tensor,len = B,保存每个 sample 的真实长度

    Returns
    -------
    restored      : Tensor, shape = [sum(lengths), C]
    """
    # 如果 lengths 不是 tensor,先转一下,后面方便用 .sum()
    if not torch.is_tensor(lengths):
        lengths = torch.tensor(lengths, device=padded_tensor.device)

    B, C, _ = padded_tensor.size()
    total_len = int(lengths.sum().item())

    # 预创建一个大的输出张量,随后依次把每个样本 slice 填进去
    restored = padded_tensor.new_empty(total_len, C)   # [∑L, C]

    start = 0
    for i in range(B):
        L = int(lengths[i].item())
        # 取出第 i 个样本有效的那部分,转成 [L, C]
        seg = padded_tensor[i, :, :L].transpose(0, 1).contiguous()  # [L, C]
        restored[start:start + L] = seg
        start += L

    return restored

def MLP(channels: list, do_bn=True):
    """ Multi-layer perceptron """
    n = len(channels)
    layers = []
    for i in range(1, n):
        layers.append(
            nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < (n-1):
            if do_bn:
                layers.append(nn.InstanceNorm1d(channels[i]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)

def attention(query, key, value):
    dim = query.shape[1]
    scores = torch.einsum('bdhn,bdhm->bhnm', query, key) / dim**.5
    prob = torch.nn.functional.softmax(scores, dim=-1)
    return torch.einsum('bhnm,bdhm->bdhn', prob, value), prob

class MultiHeadedAttention(nn.Module):
    """ Multi-head attention to increase model expressivitiy """
    def __init__(self, num_heads: int, d_model: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.dim = d_model // num_heads
        self.num_heads = num_heads
        self.merge = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.proj = nn.ModuleList([deepcopy(self.merge) for _ in range(3)])

    def forward(self, query, key, value):
        batch_dim = query.size(0)
        query, key, value = [l(x).view(batch_dim, self.dim, self.num_heads, -1)
                             for l, x in zip(self.proj, (query, key, value))]
        x, prob = attention(query, key, value)
        self.prob.append(prob)
        return self.merge(x.contiguous().view(batch_dim, self.dim*self.num_heads, -1))

class AttentionalPropagation(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int):
        super().__init__()
        self.attn = MultiHeadedAttention(num_heads, feature_dim)
        self.mlp = MLP([feature_dim*2, feature_dim*2, feature_dim])
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x, source):
        message = self.attn(x, source, source)
        return self.mlp(torch.cat([x, message], dim=1))

class AttentionalGNN(nn.Module):
    def __init__(self, feature_dim: int, layer_names: list):
        super().__init__()
        self.layers = nn.ModuleList([
            AttentionalPropagation(feature_dim, 4)
            for _ in range(len(layer_names))])
        self.names = layer_names

    def forward(self, desc0, desc1):
        for layer, name in zip(self.layers, self.names):
            layer.attn.prob = []
            if name == 'cross':
                src0, src1 = desc1, desc0
            else:  # if name == 'self':
                src0, src1 = desc0, desc1
            delta0, delta1 = layer(desc0, src0), layer(desc1, src1)
            desc0, desc1 = (desc0 + delta0), (desc1 + delta1)
        return desc0, desc1


class PPFNet_siamese(torch.nn.Module):
    def __init__(self, batch_size):
        super().__init__()

        torch.manual_seed(12345)
        mlp1_1 = Sequential(Linear(4, 128),
                    torch.nn.InstanceNorm1d(128),
                    ReLU(),
                    Linear(128, 196),
                    torch.nn.InstanceNorm1d(196),
                    ReLU(),                    
                    Linear(196, 196))
        mlp1_2 = Sequential(Linear(196, 196),
                    torch.nn.InstanceNorm1d(196),
                    ReLU(),
                    Linear(196, 256),
                    torch.nn.InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))
        self.conv1 = PPFConv(local_nn=mlp1_1,global_nn=mlp1_2)
        mlp2_1 = Sequential(Linear(260, 256), # 264=256+4(output size of encoder)+4(size of point_pair_features)
                    torch.nn.InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256),
                    torch.nn.InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))
        mlp2_2 = Sequential(Linear(256, 256),
                    torch.nn.InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256),
                    torch.nn.InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))
        self.conv2 = PPFConv(local_nn=mlp2_1,global_nn=mlp2_2)
        mlp3_1 = Sequential(Linear(260, 256), # 264=256+4(output size of encoder)+4(size of point_pair_features)
                    torch.nn.InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256),
                    torch.nn.InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))

        self.conv3 = PPFConv(local_nn=mlp3_1,global_nn=None) # PPFConv(local_nn=mlp3_1,global_nn=mlp3_2)

        mlp_gin0 = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
        )

        mlp_gin1 = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
        )
        self.SAGElayer0 = SAGEConv(256,256)
        self.norm0 = torch.nn.InstanceNorm1d(256)
        self.SAGElayer1 = SAGEConv(256,256)
        self.norm1 = torch.nn.InstanceNorm1d(256)

        self.gnn = AttentionalGNN(256, ['self', 'cross'] * 3 + ['self'])
        self.final_proj = nn.Conv1d(256,256,kernel_size=1, bias=True)

        bin_score = torch.nn.Parameter(torch.tensor(1.))
        self.register_parameter('bin_score', bin_score)

        self.classifier = Linear(256,128)
        self.norm_cls = torch.nn.InstanceNorm1d(128)

        self.batch_size = batch_size

    def match_score(self, pos1, normal1,minutiae_type1,CNN_feature1,pos2, normal2,minutiae_type2,CNN_feature2, batch1, batch2):
        edge_index1 = knn_graph(pos1, k=10, batch=batch1, loop=False)
        edge_index2 = knn_graph(pos2, k=10, batch=batch2, loop=False)
        
        minutiae_type1 = minutiae_type1.unsqueeze(0).T
        minutiae_type2 = minutiae_type2.unsqueeze(0).T

        x1 = self.process_geometric_features(pos1, normal1, minutiae_type1, edge_index1)
        list1 = [x1[batch1==i] for i in range(self.batch_size)]

        x2 = self.process_geometric_features(pos2, normal2, minutiae_type2, edge_index2)
        list2 = [x2[batch2==i] for i in range(self.batch_size)]

        list1 = pad_for_graph(list1)
        list2 = pad_for_graph(list2)

        length_x1_list = [(batch1==i).sum().item() for i in range(self.batch_size)]
        length_x2_list = [(batch2==i).sum().item() for i in range(self.batch_size)]

        attn_list1, attn_list2 = self.gnn(list1,list2)

        restored_x1 = restore_original_shape(attn_list1, torch.tensor(length_x1_list, device=attn_list1.device))
        restored_x2 = restore_original_shape(attn_list2, torch.tensor(length_x2_list, device=attn_list2.device))

        restored_x1 = global_max_pool(restored_x1, batch1) 
        pred1 = self.classifier(restored_x1)
        pred1 = self.norm_cls(pred1)
        restored_x2 = global_max_pool(restored_x2, batch2) 
        pred2 = self.classifier(restored_x2)
        pred2 = self.norm_cls(pred2)
        similarity = F.cosine_similarity(pred1, pred2, dim=1)
        pred_similarity = 0.5 * (similarity + 1.0) 

        return pred_similarity
    
    def compute_correspondence(self, pos1, normal1,minutiae_type1,CNN_feature1,pos2, normal2,minutiae_type2,CNN_feature2, batch1, batch2):
        edge_index1 = knn_graph(pos1, k=10, batch=batch1, loop=False)
        edge_index2 = knn_graph(pos2, k=10, batch=batch2, loop=False)
        
        minutiae_type1 = minutiae_type1.unsqueeze(0).T
        minutiae_type2 = minutiae_type2.unsqueeze(0).T

        x1 = self.process_geometric_features(pos1, normal1, minutiae_type1, edge_index1)
        list1 = [x1[batch1==i] for i in range(self.batch_size)]

        x2 = self.process_geometric_features(pos2, normal2, minutiae_type2, edge_index2)
        list2 = [x2[batch2==i] for i in range(self.batch_size)]

        list1 = pad_for_graph(list1)
        list2 = pad_for_graph(list2)

        length_x1_list = [(batch1==i).sum().item() for i in range(self.batch_size)]
        length_x2_list = [(batch2==i).sum().item() for i in range(self.batch_size)]

        attn_list1, attn_list2 = self.gnn(list1,list2)
        final_proj = ((attn_list1), (attn_list2))
        
        score_matrix = torch.einsum('bdn,bdm->bnm', final_proj[0], final_proj[1])
        score_matrix = score_matrix/ 256**.5
        score_matrix = log_optimal_transport(score_matrix, self.bin_score,iters=20)
        score_matrix_list = [score_matrix[i:i+1,:,:][:,0:length_x1_list[i]+1,0:length_x2_list[i]+1] for i in range(self.batch_size)]

        return score_matrix_list
       
    def process_geometric_features(self, pos, normal, minutiae_type, edge_index):
        x = self.conv1(x=None, pos=pos, normal=normal, edge_index=edge_index)
        x = x.relu()
        x = x + minutiae_type
        residual = x
        x = self.conv2(x=x, pos=pos, normal=normal, edge_index=edge_index)
        x = x.relu()
        x = self.conv3(x=x, pos=pos, normal=normal, edge_index=edge_index)
        x = self.SAGElayer0(x, edge_index)
        # x = self.norm0(x)
        x = x.relu()
        x = x + residual
        x = self.SAGElayer1(x, edge_index)
        # x = self.norm1(x)
        x = x.relu()
        return x

device = torch.device("cuda")
criterion = nn.BCELoss()  # 用于二分类的损失函数

def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

setup_seed(20)

def finetune(model, optimizer, scheduler, loader, num_epochs, criterion, device='cuda'):
    model.train()
    total_loss = 0
    loop = tqdm(loader, total=len(loader))
    
    total_loss_epoch = 0
    iter = 0
    for data in loop:
        optimizer.zero_grad()
        
        # 解包数据
        pos1, pos2, ori1, ori2, minutiae_type1, minutiae_type2, CNN_feature1, CNN_feature2, match_pair, batch_index1, batch_index2 = data
        
        # 移动到设备
        pos1, pos2 = pos1.to(device), pos2.to(device)
        ori1, ori2 = ori1.to(device), ori2.to(device)
        minutiae_type1, minutiae_type2 = minutiae_type1.to(device), minutiae_type2.to(device)
        CNN_feature1, CNN_feature2 = CNN_feature1.to(device), CNN_feature2.to(device)
        batch_index1, batch_index2 = batch_index1.to(device), batch_index2.to(device)
        
        # 前向传播
        pred_similarity = model.match_score(
            pos1, ori1, minutiae_type1, CNN_feature1,
            pos2, ori2, minutiae_type2, CNN_feature2,
            batch_index1, batch_index2
        ).squeeze()
        
        # 构建标签（1: genuine, 0: imposter）
        labels = torch.tensor(
            [(not torch.equal(x, torch.tensor([[-1, -1]]))) for x in match_pair],
            dtype=torch.float32
        ).to(device)

        loss = criterion(pred_similarity, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计信息
        total_loss += loss.item() * BATCH_SIZE
        total_loss_epoch += loss.item()
        loop.set_description(f'Epoch [{epoch}/{num_epochs}]')
        loop.set_postfix(loss=loss.item())

        # 日志记录
        with open('log.txt', 'a+') as Note:
            Note.write(f'iter = {iter}; Loss = {loss.item()}\n')
        
        iter += 1

    scheduler.step()

    return total_loss / len(loader.dataset)

if __name__ == '__main__':
    BATCH_SIZE = 64
    num_epochs = 100

    '''
    去掉了clip_norm层 并且把batchNorm1d改成了instanceNorm1d, scheduler改了之后lr下降没那么快了,这些措施最终使得Siamese式训练可以收敛

    我还发现 训练和推理即使是同样的输入数据 结果都会大相径庭, 因为在网络的mlp1_1等层中 有batchnorm层. 把batchnorm改成instancenorm就好了


    训练经验：
    我发现, 如果mlp层使用batchnorm, 并且数据增强进行训练, 而且训练很多个epoch过拟合, 那么模型的bn层就会大大过拟合, 导致推理的时候和训练结果大相径庭。反而是训练很少个epoch 泛化效果好。
            如果mlp层使用batchnorm,并且训练的时候数据不增强,则推理的时候和训练的时候差异不大, 因为bn层是相似的
            如果mlp层使用instancenorm,并且数据增强,训练多个epoch, 即使过拟合 效果也很好。
    '''

    model = PPFNet_siamese(BATCH_SIZE).cuda()

    model_ckpt = torch.load('./checkpoints_siamese/pretrained.pth')['minutiaeGraphNet']
    model_dict = model.state_dict()
    model_ckpt = {k: v for k, v in model_ckpt.items() if k in model_dict and v.size()==model_dict[k].size()}
    model_dict.update(model_ckpt)
    model.load_state_dict(model_ckpt,strict=False)

    train_dataset = OurDataset(match_data_path='./minutiae3D/all_data_except_ZJU/corr_numpy/',minutiae_data_path='./minutiae3D/all_data_except_ZJU/yolo_extracted_numpy/',CNN_feature_path=None,PROB_SELF_AUGMENT=0.05,PROB_GENUINE=0.35,augment=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, collate_fn=collate_wrapper,num_workers=8)

    optimizer = torch.optim.SGD([{'params': model.parameters()}], lr=0.001, weight_decay=0.0001, momentum=0.9) # lr = 0.001, weight_decay = 0.0001; SGD optimizer is recommended, since Adam optimizer is not stable;
    
    scheduler = StepLR(optimizer, step_size=10, gamma=0.6)

    for epoch in range(0, num_epochs+1):
        loss = finetune(model,optimizer,scheduler, train_loader,num_epochs,criterion)
        print(f'Epoch: {epoch:02d}, Loss: {loss:.4f}')

        if epoch%3 == 0:
            torch.save({
                'minutiaeGraphNet': model.state_dict()
            },'./checkpoints_siamese/'+'%03d.pth'%epoch
            )
