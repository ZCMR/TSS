
import copy
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable


class BoundaryAwareAttention(nn.Module):

    def __init__(self, hidden_dim):
        super(BoundaryAwareAttention, self).__init__()
        self.hidden_dim = hidden_dim
        # 用于将边界锚点转换为Query的线性层
        self.query_linear = nn.Linear(hidden_dim * 2, hidden_dim)  # 拼接起始和结束，所以是2*hidden_dim
        # 用于计算注意力分数的线性层
        self.key_linear = nn.Linear(hidden_dim, hidden_dim)
        self.value_linear = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, hidden_states, boundary_indices):
        batch_size, seq_len, hidden_dim = hidden_states.shape

        # 1. 获取边界锚点
        start_indices = boundary_indices[:, 0]  # [batch_size]
        end_indices = boundary_indices[:, 1]-1  # [batch_size]
        if (start_indices < 0).any() or (start_indices >= seq_len).any():
            invalid_indices = torch.where((start_indices < 0) | (start_indices >= seq_len))[0]
            print(f"无效的起始索引: {start_indices[invalid_indices]}, 序列长度: {seq_len}")
            # 将无效索引钳制到有效范围
            start_indices = torch.clamp(start_indices, 0, seq_len - 1)
        
        if (end_indices < 0).any() or (end_indices >= seq_len).any():
            invalid_indices = torch.where((end_indices < 0) | (end_indices >= seq_len))[0]
            print(f"无效的结束索引: {end_indices[invalid_indices]}, 序列长度: {seq_len}")
            # 将无效索引钳制到有效范围
            end_indices = torch.clamp(end_indices, 0, seq_len - 1)
        
        # 确保结束索引不小于起始索引
        if (end_indices < start_indices).any():
            invalid_pairs = torch.where(end_indices < start_indices)[0]
            print(f"结束索引小于起始索引: {list(zip(start_indices[invalid_pairs].tolist(), end_indices[invalid_pairs].tolist()))}")
            # 将结束索引设置为至少等于起始索引
            end_indices = torch.max(end_indices, start_indices)
            # 使用gather获取边界位置的隐藏状态
        start_states = torch.gather(hidden_states, 1,
                                    start_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, hidden_dim)).squeeze(
            1)  # [batch_size, hidden_dim]
        end_states = torch.gather(hidden_states, 1,
                                  end_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, hidden_dim)).squeeze(
            1)  # [batch_size, hidden_dim]

        # 拼接起始和结束状态形成边界锚点
        boundary_anchors = torch.cat([start_states, end_states], dim=-1)  # [batch_size, 2*hidden_dim]

        # 2. 将边界锚点转换为Query
        query = self.query_linear(boundary_anchors).unsqueeze(1)  # [batch_size, 1, hidden_dim]

        # 3. 将完整隐藏状态作为Key和Value
        key = self.key_linear(hidden_states)  # [batch_size, seq_len, hidden_dim]
        value = self.value_linear(hidden_states)  # [batch_size, seq_len, hidden_dim]

        # 4. 计算注意力分数
        scores = torch.matmul(query, key.transpose(-2, -1))  # [batch_size, 1, seq_len]
        scores = scores / (self.hidden_dim ** 0.5)

        # 5. 应用注意力掩码（可选，如果需要忽略padding）
        # attention_mask = attention_mask.unsqueeze(1)  # [batch_size, 1, seq_len]
        # scores = scores.masked_fill(attention_mask == 0, -1e9)

        # 6. 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)  # [batch_size, 1, seq_len]

        # 7. 应用注意力权重到Value上
        attended_output = torch.matmul(attention_weights, value)  # [batch_size, 1, hidden_dim]
        attended_output = attended_output.squeeze(1)  # [batch_size, hidden_dim]

        return attended_output, attention_weights

class AspectGuidedAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout=0.1):
        super(AspectGuidedAttention, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        # 查询、键、值的线性变换
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        
        # 方面词引导的线性变换
        self.aspect_query = nn.Linear(hidden_size, hidden_size)
        self.aspect_key = nn.Linear(hidden_size, hidden_size)
        
        # 输出线性变换
        self.output_linear = nn.Linear(hidden_size, hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, hidden_states, aspect_reps, mask, asp_wn, attention_mask=None, relation_embeddings=None):
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # 线性变换
        Q = self.query(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 方面词引导的变换
        Q_aspect = self.aspect_query(aspect_reps).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K_aspect = self.aspect_key(aspect_reps).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        
        # 添加方面词引导的注意力偏置
        aspect_bias = torch.matmul(Q_aspect, K_aspect.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        scores = scores + aspect_bias
        
        # 如果提供了关系嵌入，添加关系偏置
        if relation_embeddings is not None:
            # 调整关系嵌入的形状以匹配注意力头
            relation_embeddings = relation_embeddings.view(batch_size, seq_len, seq_len, self.num_heads, self.head_dim)
            relation_embeddings = relation_embeddings.permute(0, 3, 1, 2, 4)  # [batch_size, num_heads, seq_len, seq_len, head_dim]
            
            # 计算关系注意力偏置
            relation_bias = torch.matmul(Q.unsqueeze(3), relation_embeddings.transpose(-2, -1)).squeeze(3)
            scores = scores + relation_bias
        
        # 应用注意力掩码
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, seq_len]
            scores = scores.masked_fill(attention_mask == 0, -1e9)
        
        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力权重
        context = torch.matmul(attention_weights, V)

        # 转换回原始形状
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        
        # 输出线性变换
        #output = self.output_linear(context)
        output = (context*mask).sum(dim=1)/asp_wn
        #print(output)
        #output = torch.mean(context, dim=1)
        return output


class SynergisticFusionGate(nn.Module):

    def __init__(self, hidden_dim):
        super(SynergisticFusionGate, self).__init__()
        self.gate_linear = nn.Linear(hidden_dim, hidden_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, internal_rep, external_rep):
        """
        :param internal_rep: [batch_size, hidden_dim] 内部流表示
        :param external_rep: [batch_size, hidden_dim] 外部流表示
        :return: fused_representation: [batch_size, hidden_dim]
        """
        #fuse = torch.cat((internal_rep,external_rep), dim=1)
        # 以外部流为主生成门控值
        gate = self.sigmoid(self.gate_linear(external_rep))  # [batch_size, hidden_dim]

        # 门控融合
        fused_representation = gate * internal_rep + (1 - gate) * external_rep

        return fused_representation, gate