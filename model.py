import torch
from torch_cluster import knn_graph, radius_graph
from torch.nn import Sequential, Linear, ReLU, InstanceNorm1d
from torch_geometric.nn import MessagePassing, global_max_pool, global_mean_pool
from utils import PPFConv
import torch.nn.functional as F
from torch_geometric.transforms import Compose, RandomRotate
from torch.optim.lr_scheduler import StepLR
from utils import ArcMarginProduct,AddMarginProduct,SphereProduct, FocalLoss
from torch import nn
from torch_geometric.nn import SAGEConv
from copy import deepcopy
from torch.nn import DataParallel
from torch.nn.utils.rnn import pad_sequence
from utils import find_matches

def pad_for_graph(input_list,MAX_LEN_PAD = 100):
    '''
    if the longest length of list in the input_list is smaller than MAX_LEN_PAD, then we
    pad all the lists in the input_list to MAX_LEN_PAD.
    '''
    input_list = pad_sequence(input_list,batch_first=True).permute(0,2,1)
    if input_list.size(2) < MAX_LEN_PAD:
        input_list = torch.nn.functional.pad(input_list, (0, 100 - input_list.size(2)), value=0)
    return input_list

def restore_original_shape(padded_tensor, lengths, original_x):
    """
    Args:
        padded_tensor (torch.Tensor): A padded tensor of shape [batch_size, feature_dim, max_seq_length]
        lengths (list of int): A list containing the actual lengths for each sequence in the batch.
        original_x (torch.Tensor): The original tensor before padding, used to match the shape.

    Returns:
        torch.Tensor: A tensor with the same shape as `original_x`.
    """
    # Initialize an empty list to hold the unpadded tensors
    unpadded_tensors = []
    
    # Iterate over each item in the batch and slice according to its original length
    for i, length in enumerate(lengths):
        # Slice the padded tensor to remove padding and match the original length
        unpadded_tensor = padded_tensor[i, :, :length].permute(1, 0)  # permute back to [length, feature_dim]
        unpadded_tensors.append(unpadded_tensor)
    
    # Combine all tensors into a single tensor that matches the shape of `original_x`
    # Assuming `original_x` is a list of tensors, we concatenate them along the first dimension
    restored_tensor = torch.cat(unpadded_tensors, dim=0)
    
    return restored_tensor


def log_sinkhorn_iterations(Z, log_mu, log_nu, iters: int):
    """ Perform Sinkhorn Normalization in Log-space for stability"""
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
    return Z + u.unsqueeze(2) + v.unsqueeze(1)


def log_optimal_transport(scores, alpha, iters: int):
    """ Perform Differentiable Optimal Transport in Log-space for stability"""
    b, m, n = scores.shape
    one = scores.new_tensor(1)
    ms, ns = (m*one).to(scores), (n*one).to(scores)

    bins0 = alpha.expand(b, m, 1)
    bins1 = alpha.expand(b, 1, n)
    alpha = alpha.expand(b, 1, 1)

    couplings = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)

    norm = - (ms + ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])
    log_mu, log_nu = log_mu[None].expand(b, -1), log_nu[None].expand(b, -1)

    Z = log_sinkhorn_iterations(couplings, log_mu, log_nu, iters)
    Z = Z - norm  # multiply probabilities by M+N
    return Z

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

class Extractor(nn.Module):
    def __init__(self):
        super(Extractor, self).__init__()
        self.layer1 = SAGEConv(256, 256)
        self.layer2 = SAGEConv(256, 256)
        self.layer3 = SAGEConv(256, 256)

    def forward(self, x, edge_index):
        x = self.layer1(x, edge_index).relu()
        x = self.layer2(x, edge_index).relu()
        x = self.layer3(x, edge_index).relu()
        return x

class PPFNet(torch.nn.Module):
    def __init__(self, batch_size, freeze_partial=False):
        super().__init__()

        torch.manual_seed(12345)
        mlp1_1 = Sequential(Linear(4, 128),
                    InstanceNorm1d(128),
                    ReLU(),
                    Linear(128, 196),
                    InstanceNorm1d(196),
                    ReLU(),                    
                    Linear(196, 196))
        mlp1_2 = Sequential(Linear(196, 196),
                    InstanceNorm1d(196),
                    ReLU(),
                    Linear(196, 256),
                    InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))
        self.conv1 = PPFConv(local_nn=mlp1_1,global_nn=mlp1_2)
        mlp2_1 = Sequential(Linear(260, 256), # 264=256+4(output size of encoder)+4(size of point_pair_features)
                    InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256),
                    InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))
        mlp2_2 = Sequential(Linear(256, 256),
                    InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256),
                    InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))
        self.conv2 = PPFConv(local_nn=mlp2_1,global_nn=mlp2_2)
        mlp3_1 = Sequential(Linear(260, 256), # 264=256+4(output size of encoder)+4(size of point_pair_features)
                    InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256),
                    InstanceNorm1d(256),
                    ReLU(),
                    Linear(256, 256))

        self.conv3 = PPFConv(local_nn=mlp3_1,global_nn=None) # PPFConv(local_nn=mlp3_1,global_nn=mlp3_2)
        self.SAGElayer0 = SAGEConv(256,256)
        self.bn0 = torch.nn.InstanceNorm1d(256)
        self.SAGElayer1 = SAGEConv(256,256)
        self.bn1 = torch.nn.InstanceNorm1d(256)

        self.cnn_conv1 = SAGEConv(128,256)
        self.cnn_conv2 = SAGEConv(256,256)
        self.cnn_conv3 = SAGEConv(256,256)
        self.cnn_conv4 = SAGEConv(256,256)
        self.cnn_conv5 = SAGEConv(256,256)

        self.gnn = AttentionalGNN(256, ['self', 'cross'] * 5)
        self.final_proj = nn.Conv1d(256,256,kernel_size=1, bias=True)

        self.cross_match = AttentionalGNN(256, ['self', 'cross'] * 2)
        self.match_proj = nn.Conv1d(256,256,kernel_size=1, bias=True)

        bin_score = torch.nn.Parameter(torch.tensor(1.))
        self.register_parameter('bin_score', bin_score)

        self.deep_extractor = Extractor()

        self.classifier = Linear(256,128)
        self.BN_cls = torch.nn.InstanceNorm1d(128)

        self.batch_size = batch_size

        if freeze_partial: # the basic feature extraction modules should be frozen during fine-tuning
            for name, param in self.named_parameters():
                # if 'gnn' not in name and 'final_proj' not in name:
                #     param.requires_grad = False
                if 'deep_extractor' not in name and 'classifier' not in name:
                    param.requires_grad = False

    def forward(self, pos1, normal1,minutiae_type1,CNN_feature1,pos2, normal2,minutiae_type2,CNN_feature2, batch1, batch2):
        edge_index1 = knn_graph(pos1, k=5, batch=batch1, loop=False)
        edge_index2 = knn_graph(pos2, k=5, batch=batch2, loop=False)

        # edge_index1 = radius_graph(pos1, r=0.6, batch=batch1,max_num_neighbors=12,num_workers=8)
        # edge_index2 = radius_graph(pos2, r=0.6, batch=batch2,max_num_neighbors=12,num_workers=8)
        
        minutiae_type1 = minutiae_type1.unsqueeze(0).T
        minutiae_type2 = minutiae_type2.unsqueeze(0).T

        x_cnn1 = self.process_cnn_features(CNN_feature1, edge_index1)
        x1 = self.process_geometric_features(pos1, normal1, minutiae_type1, edge_index1)
        x1 = x1 + x_cnn1
        list1 = [x1[batch1==i] for i in range(self.batch_size)]

        x_cnn2 = self.process_cnn_features(CNN_feature2, edge_index2)
        x2 = self.process_geometric_features(pos2, normal2, minutiae_type2, edge_index2)
        x2 = x2 + x_cnn2
        list2 = [x2[batch2==i] for i in range(self.batch_size)]

        list1 = pad_for_graph(list1)
        list2 = pad_for_graph(list2)

        length_x1_list = [(batch1==i).sum().item() for i in range(self.batch_size)]
        length_x2_list = [(batch2==i).sum().item() for i in range(self.batch_size)]

        list1, list2 = self.gnn(list1,list2)
        '''
        the shape ofpadded list1/list2 is different from graph x1/x2
        if you want to reshape the list1/list2 to the same as x1/x2 by removing the padded nodes,
        please use:
        restored_x1 = restore_original_shape(list1, length_x1_list, x1)
        restored_x2 = restore_original_shape(list2, length_x2_list, x2)
        '''

        final_proj = (self.final_proj(list1), self.final_proj(list2))
        
        score_matrix = torch.einsum('bdn,bdm->bnm', final_proj[0], final_proj[1])
        score_matrix = score_matrix/ 256**.5
        score_matrix = log_optimal_transport(score_matrix, self.bin_score,iters=20)
        score_matrix_list = [score_matrix[i:i+1,:,:][:,0:length_x1_list[i]+1,0:length_x2_list[i]+1] for i in range(self.batch_size)]

        return score_matrix_list
    
    def finetune_classify(self, pos, normal,minutiae_type,CNN_feature, batch):
        edge_index = knn_graph(pos, k=5, batch=batch, loop=False)
        minutiae_type = minutiae_type.unsqueeze(0).T

        # x_cnn = self.process_cnn_features(CNN_feature, edge_index)
        x = self.process_geometric_features(pos, normal, minutiae_type, edge_index)
        # x = x + x_cnn
        # x = x.relu()
        x = self.deep_extractor(x, edge_index)
        x = global_max_pool(x, batch) 
        pred = self.classifier(x)
        pred = self.BN_cls(pred)
        return pred

    def match_score(self, pos1, normal1,minutiae_type1,CNN_feature1,pos2, normal2,minutiae_type2,CNN_feature2, batch1, batch2):
        edge_index1 = knn_graph(pos1, k=5, batch=batch1, loop=False)
        edge_index2 = knn_graph(pos2, k=5, batch=batch2, loop=False)
        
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

        final_proj = (self.final_proj(attn_list1), self.final_proj(attn_list2))
        score_matrix = torch.einsum('bdn,bdm->bnm', final_proj[0], final_proj[1])
        score_matrix = score_matrix/ 256**.5
        score_matrix = log_optimal_transport(score_matrix, self.bin_score,iters=20)
        score_matrix_list = [score_matrix[i:i+1,:,:][:,0:length_x1_list[i]+1,0:length_x2_list[i]+1] for i in range(self.batch_size)]

        return score_matrix_list

    def process_cnn_features(self, cnn_feature, edge_index):
        x = self.cnn_conv1(cnn_feature, edge_index).relu()
        residual = x
        x = self.cnn_conv2(x, edge_index).relu()
        x = self.cnn_conv3(x, edge_index).relu()
        x = self.cnn_conv4(x, edge_index).relu()
        x = x + residual
        x = self.cnn_conv5(x, edge_index).relu()
        return x
    
    def process_geometric_features(self, pos, normal, minutiae_type, edge_index):
        x = self.conv1(x=None, pos=pos, normal=normal, edge_index=edge_index)
        x = x.relu()
        x = x + minutiae_type
        residual = x
        x = self.conv2(x=x, pos=pos, normal=normal, edge_index=edge_index)
        x = x.relu()
        x = self.conv3(x=x, pos=pos, normal=normal, edge_index=edge_index)
        x = self.SAGElayer0(x, edge_index)
        x = self.bn0(x)
        x = x.relu()
        x = x + residual
        x = self.SAGElayer1(x, edge_index)
        x = self.bn1(x)
        x = x.relu()
        return x