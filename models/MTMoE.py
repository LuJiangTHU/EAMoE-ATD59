import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# 方法2：使用Lambda层封装转置操作
class BatchNorm1dLastDim(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.bn = nn.BatchNorm1d(num_features)

    def forward(self, x):
        # 输入形状: [batch_size, sequence_length, features]
        x_transposed = x.transpose(1, 2)  # 转置为 [batch_size, features, sequence_length]
        output = self.bn(x_transposed)
        return output.transpose(1, 2)  # 转回 [batch_size, sequence_length, features]


# define the expert
class Expert(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_rate):
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.batchnorm = BatchNorm1dLastDim(hidden_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        out = self.fc1(x)
        # out = self.batchnorm(out)
        out = self.dropout(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out



class MTMoE_block(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts, dropout_rate):
        super(MTMoE_block, self).__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        self.hidden_dim = round((input_dim + output_dim) / 2)

        self.experts = nn.ModuleList([
            Expert(self.input_dim, self.hidden_dim, self.output_dim, self.dropout_rate)
            for _ in range(num_experts)
        ])

        # self.experts = nn.ModuleList([
        #     Expert(self.input_dim, self.output_dim, self.dropout_rate)
        #     for _ in range(num_experts)
        # ])

        self.gate = nn.Linear(input_dim, num_experts)


    def forward(self, x):
        # x: (B, N, D)
        # B: batchsize
        # N: number for endpoint
        # D: input_dim, the dimension of (compound embedding, endpoint_embedding)

        # compute the gate output
        logits = self.gate(x)  # (B, N, num_experts)
        gates_soft = torch.softmax(logits, dim= -1)

        # top-1 expert
        _, selected_experts = torch.max(gates_soft, dim= -1)  # (B,N)

        # generate hard gate（STE）
        gates_hard = torch.zeros_like(gates_soft).scatter_(
            -1, selected_experts.unsqueeze(-1), 1.0
        )

        # forward: hard gate，backword: soft gate
        gates = gates_hard - gates_soft.detach() + gates_soft

        expert_outputs = torch.stack(
            [expert(x) for expert in self.experts],
            dim=2
        )  # (B, N, num_experts, output_dim)
           # gates (B, N, num_experts)

        # output: (B, N, output_dim)
        output = torch.einsum('bijk,bij->bik', expert_outputs, gates)

        return output


class MTMoE(nn.Module):
    def __init__(self, opt):
        super(MTMoE, self).__init__()
        self.input_dim = opt['compound_input_dim'] + opt['endpoint_embedding_dim']
        self.endpoint_embedding_dim = opt['endpoint_embedding_dim']
        self.output_dim = opt['output_dim']
        self.num_experts = opt['num_experts']
        self.num_layers = opt['num_layers']
        self.dropout_rate = opt['dropout_rate']
        self.num_endpoint = opt['num_endpoints']

        self.tail_w = nn.Parameter(0.1 * torch.rand(self.output_dim[-1]),
                                   requires_grad=True)

        self.init_endpoint_inputs = nn.Parameter(self.init_endpoint_input(), requires_grad=False) #(N,d_0)


        assert self.init_endpoint_inputs.size(0) == self.num_endpoint
        init_endpoint_dim = self.init_endpoint_inputs.size(1)

        self.endpoint_W = nn.Parameter(0.1*torch.rand(init_endpoint_dim, self.endpoint_embedding_dim),
                                       requires_grad=True)

        if type(self.output_dim) == int:
            self.output_dim = [self.output_dim for _ in range(self.num_layers)]
        assert (type(self.output_dim) ==list and len(self.output_dim) == self.num_layers)

        if type(self.dropout_rate) == float:
            self.dropout_rate =[self.dropout_rate for _ in range(self.num_layers)]
        assert(type(self.dropout_rate)==list and len(self.dropout_rate)==self.num_layers)

        if type(self.num_experts) == int:
            self.num_experts =[self.num_experts for _ in range(self.num_layers)]
        assert(type(self.num_experts)==list and len(self.num_experts)==self.num_layers)

        hidden_dim = [self.input_dim, ] + self.output_dim  # [d, 800, 500, 300, 64]

        self.model = nn.ModuleList(
            [MTMoE_block(input_dim=hidden_dim[i],
                         output_dim=hidden_dim[i+1],
                         num_experts=self.num_experts[i],
                         dropout_rate=self.dropout_rate[i]) for i in range(self.num_layers)]
        )

        # self.batchnorm = nn.ModuleList(
        #     [nn.BatchNorm1d(hidden_dim[i]) for i in range(self.num_layers)]
        # )


    def init_endpoint_input(self, file_read='./input_feature.csv'):
        input_feature = torch.FloatTensor(np.loadtxt(file_read, delimiter=',')[1:])
        return input_feature

    def forward(self, x):
        # x: (B, 1024)

        endpoint_embedding = torch.mm(self.init_endpoint_inputs, self.endpoint_W) # (N, 128)

        # 扩展维度以准备拼接
        x_expanded = x.unsqueeze(1)  # 形状变为 [B, 1, 1024]
        endpoint_embedding_expanded = endpoint_embedding.unsqueeze(0)  # 形状变为 [1, N, 128]

        # 通过广播机制自动扩展
        # 拼接张量
        x = torch.cat([x_expanded.expand(-1, self.num_endpoint, -1),
                               endpoint_embedding_expanded.expand(x.size(0), -1, -1)], dim=2)

        for i in range(self.num_layers):
            # x = self.batchnorm[i](x)
            x = self.model[i](x)

        # x: (B, N, 64)
        # tail_w: (, 64)
        result  = torch.einsum('bnd,d->bn', x, self.tail_w)


        return result



    def output_embedding(self, x):
        # x: (B, 1024)
        endpoint_embedding = torch.mm(self.init_endpoint_inputs, self.endpoint_W) # (N, 128)

        # 扩展维度以准备拼接
        x_expanded = x.unsqueeze(1)  # 形状变为 [B, 1, 1024]
        endpoint_embedding_expanded = endpoint_embedding.unsqueeze(0)  # 形状变为 [1, N, 128]

        # 通过广播机制自动扩展
        # 拼接张量
        x = torch.cat([x_expanded.expand(-1, self.num_endpoint, -1),
                               endpoint_embedding_expanded.expand(x.size(0), -1, -1)], dim=2)

        for i in range(self.num_layers):
            x = self.model[i](x)

        result = x
        return result


    def output_selected_expert(self, x, layer_id):
        # x: (B, 1024)
        endpoint_embedding = torch.mm(self.init_endpoint_inputs, self.endpoint_W) # (N, 128)

        # 扩展维度以准备拼接
        x_expanded = x.unsqueeze(1)  # 形状变为 [B, 1, 1024]
        endpoint_embedding_expanded = endpoint_embedding.unsqueeze(0)  # 形状变为 [1, N, 128]

        # 通过广播机制自动扩展
        # 拼接张量
        x = torch.cat([x_expanded.expand(-1, self.num_endpoint, -1),
                               endpoint_embedding_expanded.expand(x.size(0), -1, -1)], dim=2)


        for i in range(self.num_layers):
            if i == layer_id:
                logits = self.model[i].gate(x) # (B, N, num_experts of layer i)
                gates_soft = torch.softmax(logits, dim=-1)
                # top-1 expert
                _, selected_expert = torch.max(gates_soft, dim=-1)  # (B,N)

            x = self.model[i](x)

        return selected_expert



def create_model(opt):
    return MTMoE(opt)




