from pytorchvideo.models.hub import slowfast_r50
from torch import nn
import torch


class slowfast(torch.nn.Module):
    def __init__(self):
        super(slowfast, self).__init__()
        slowfast_pretrained_features = slowfast_r50(pretrained=False).blocks


        self.feature_extraction = torch.nn.Sequential()
        self.slow_avg_pool = torch.nn.Sequential()
        self.fast_avg_pool = torch.nn.Sequential()
        self.adp_avg_pool = torch.nn.Sequential()

        for x in range(0, 5):
            self.feature_extraction.add_module(str(x), slowfast_pretrained_features[x])



        self.slow_avg_pool.add_module('slow_avg_pool', slowfast_pretrained_features[5].pool[0])
        self.fast_avg_pool.add_module('fast_avg_pool', nn.AdaptiveAvgPool2d(output_size=1))
        self.adp_avg_pool.add_module('adp_avg_pool', slowfast_pretrained_features[6].output_pool)

        self.num_positions = 2000
        self.position_embedding = nn.Embedding(self.num_positions, 256)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)), persistent=False)


    def forward(self, x):
        x=x.to(self.position_ids.device)
        self.feature_extraction.to(self.position_ids.device)

        xx = x.unsqueeze(0).transpose(1, 2)[:, :, :round(x.shape[0] / 4)]
        a = []
        a.append([xx][0])
        a.append([x.unsqueeze(0).transpose(1, 2)][0])
        x1 = self.feature_extraction(a)

        fast_feature = x1[1]

        fast_feature = self.fast_avg_pool(fast_feature).squeeze(0).squeeze(-1).squeeze(-1).transpose(0, 1)

        embeddings = fast_feature
        embeddings = embeddings + self.position_embedding(self.position_ids)[0,:x.shape[0]]
        return embeddings
