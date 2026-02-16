import torch.nn as nn
import torch.nn.functional as F
import functools
import torch
import numpy as np
from .. import bigvgan

class SNRNet(nn.Module):

    def __init__(self
    ):
        super().__init__()

        self.convt_out = 32

        self.conv5x5_1 = nn.Conv2d(2, 32, 5, padding=2)
        self.maxpool2x2_1 = nn.MaxPool2d(2)
        self.conv3x3_1 = nn.Conv2d(32, 32, 3, padding=1)
        self.maxpool2x1_1 = nn.MaxPool2d((2, 1))

        self.convt_1 = nn.Conv2d(32, self.convt_out, (64, 1), padding=0)
        self.convt_2 = nn.Conv2d(32, self.convt_out, (64, 2), padding=0)
        self.convt_3 = nn.Conv2d(32, self.convt_out, (64, 4), padding=0)
        self.convt_4 = nn.Conv2d(32, self.convt_out, (64, 8), padding=0)

        self.maxpoolt_1 = nn.MaxPool2d((1, 8))
        self.maxpoolt_2 = nn.MaxPool2d((1, 7))
        self.maxpoolt_3 = nn.MaxPool2d((1, 5))
        self.maxpoolt_4 = nn.MaxPool2d((1, 1))

        self.blstm = nn.LSTM(self.convt_out*4, 128, 1, batch_first=True, bidirectional=True)

        # self.fc_128 = nn.Linear(1024, 128)
        # self.fc_32 = nn.Linear(128, 32)
        # self.fc_1 = nn.Linear(32, 1)

        self.fc = nn.Linear(1024, 1)
        self.learnable_weightx_weighty_sigma = torch.nn.Linear(256, 2*257)

        self.sigmoid = nn.Sigmoid()


    def forward(self, condout, y):
        condout = condout.squeeze(2)
        condout_mag = (torch.clamp(condout[:,0]**2 + condout[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1)
        y = y.squeeze(2)
        y_mag = (torch.clamp(y[:,0]**2 + y[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1)
        x = torch.cat([y_mag[:,:,1:], condout_mag[:,:,1:]], 2)
        # x = y[:,:,1:]
        B,_,_,T = x.shape
        remainder = T % 16
        if remainder != 0:
            pad_len = 16 - remainder
            # F.pad 的参数是 [最后一维pad_left, pad_right, 倒数第二维pad_left, pad_right, ...]
            x = F.pad(x, (0, pad_len))  
            
        # x = [B, 2, 256, T] : [B, C, F, T]
        time_clusters = x.shape[3]//16

        x_btcf = x.permute(0, 3, 1, 2) # [B, T, 2, 256]
        x_split = x_btcf.reshape(-1, 16, 2, 256) # [B*(T/16), 16, 2, 256] , batch dim 상위 (T/16)개가 1st batch, 그다음 (T/16)개가 2nd batch, ...
        x_split = x_split.permute(0, 2, 3, 1) # [B*(T/16), 2, 256, 16] B*(T/16) batch, 1 channel, 256 frequency bins, 16 time frames

        

        features = self.conv5x5_1(x_split) # [B*(T/16), 32, 256, 16]
        # features = self.act(features)
        features = self.maxpool2x2_1(features) # [B*(T/16), 32, 128, 8]
        features = self.conv3x3_1(features) # [B*(T/16), 32, 128, 8]
        # features = self.act(features)
        features = self.maxpool2x1_1(features) # [B*(T/16), 32, 64, 8]
        
        features_1 = self.convt_1(features) # [B*(T/16), 384, 1, 8]
        features_2 = self.convt_2(features) # [B*(T/16), 384, 1, 7]
        features_3 = self.convt_3(features) # [B*(T/16), 384, 1, 5]
        features_4 = self.convt_4(features) # [B*(T/16), 384, 1, 1]
 
        features_1 = self.maxpoolt_1(features_1) # [B*(T/16), 384, 1, 1]
        features_2 = self.maxpoolt_2(features_2) # [B*(T/16), 384, 1, 1]
        features_3 = self.maxpoolt_3(features_3) # [B*(T/16), 384, 1, 1]
        features_4 = self.maxpoolt_4(features_4) # [B*(T/16), 384, 1, 1]

        features = torch.cat((features_1, features_2, features_3, features_4), dim=1) # [B*(T/16), 1536, 1, 1]
        features = features.squeeze(3).squeeze(2) # [B*(T/16), 1536]

        features = features.reshape([B, time_clusters, self.convt_out*4]) # [B, T/16, 1536]
        features, _ = self.blstm(features) # [B, T/16, 256=128*2]
        feature_upsampling = F.interpolate(
                                            features.transpose(-2,-1), 
                                            scale_factor=16,  # F 维不变, T 维放大 4 倍
                                            mode="linear",      # 或者 "nearest" / "bicubic" 等
                                            align_corners=False
                                        )[...,:T].transpose(-2,-1)

        features_avg = torch.mean(features, dim=1) # [B, 256]
        features_std = torch.std(features, dim=1) # [B, 256]
        features_min, _ = torch.min(features, dim=1) # [B, 256]
        features_max, _ = torch.max(features, dim=1) # [B, 256]

        features = torch.cat((features_avg, features_std, features_min, features_max), dim=1) # [B, 1024]
    
        # features = self.fc_128(features) # [B, 128]
        # features = self.fc_32(features) # [B, 32]
        # features = self.fc_1(features) # [B, 1]

        features = self.fc(features)
        
        # out = self.sigmoid(features) # [B, 1], groudtruth = normalized noise size i.e. SNR -inf->1, SNR 0->0.7, SNR inf->0
        out = 10**(-(features-7.5)/5)/(1+10**(-(features-7.5)/5))
        weightx_weighty = self.sigmoid(self.learnable_weightx_weighty_sigma(feature_upsampling))

        return out, weightx_weighty.transpose(2,1)


class SNRNet_Naive(nn.Module):

    def __init__(self
    ):
        super().__init__()

       
        self.learnable_weightx_weighty_sigma = torch.nn.Linear(2*257, 2*257)
        # self.learnable_weightx_weighty_sigma2 = torch.nn.Linear(2*257, 3*257)

        self.sigmoid = nn.Sigmoid()
        # self.prelu = torch.nn.PReLU() #

    def forward(self, condout, y, z):
        condout = condout.squeeze(2)
        condout_mag = (torch.clamp(condout[:,0]**2 + condout[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1)
        y = y.squeeze(2)
        y_mag = (torch.clamp(y[:,0]**2 + y[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1)
        z = z.squeeze(2) # 
        z_mag = (torch.clamp(z[:,0]**2 + z[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1) #
        x = torch.cat([y_mag, condout_mag], 2).squeeze(1)
        B,_,T = x.shape
        
        weightx_weighty = self.sigmoid(self.learnable_weightx_weighty_sigma(x.transpose(1,2)))

        # weightx_weighty = self.prelu(self.learnable_weightx_weighty_sigma(x.transpose(1,2)))
        # weightx_weighty = self.sigmoid(self.learnable_weightx_weighty_sigma2(weightx_weighty))

        return weightx_weighty.transpose(2,1)

class SBNet_Interleaving(nn.Module):

    def __init__(self, act_type="prelu"):
        super().__init__()

       
        self.sb_conv = torch.nn.Conv2d(1, 3, kernel_size=(3,3), stride=(3,1), padding=(0,1))
        self.sb_linear = torch.nn.Linear(3*257, 3*257)

        self.sigmoid = nn.Sigmoid()
        if act_type == "snake":
            self.sb_act = bigvgan.AliasFreeSnake(3*257, alpha_logscale=True, featureshape='btf')
        elif act_type == "snakebeta":
            self.sb_act = bigvgan.AliasFreeSnake(
                3*257, alpha_logscale=True, beta=True, featureshape='btf'
            )
        elif act_type == "prelu":
            self.sb_act = torch.nn.PReLU()
        elif act_type == "none":
            self.sb_act = lambda x: x  # identity
        else:
            raise ValueError("'act_type' should be one of [prelu | snake]")

        self.layernorm1 = torch.nn.LayerNorm(3*257)
        self.layernorm2 = torch.nn.LayerNorm(3*257)

    def forward(self, condout, y, z):
        condout = condout.squeeze(2)
        condout_mag = (torch.clamp(condout[:,0]**2 + condout[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1)
        y = y.squeeze(2)
        y_mag = (torch.clamp(y[:,0]**2 + y[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1)
        z = z.squeeze(2) # 
        z_mag = (torch.clamp(z[:,0]**2 + z[:,1]**2, min=torch.finfo(torch.float32).tiny) ** 0.5).unsqueeze(1) #
        x = torch.stack([y_mag, condout_mag, z_mag], 2).squeeze(1)
        B,C,_,T = x.shape
        x = x.permute(0,2,1,3)
        x = x.reshape([B,-1,T]).unsqueeze(1) # B,1,3F,T
        x = self.sb_conv(x) # B,3,F,T
        x = x.reshape([B,-1,T]) #B,3F,T
        x = self.sb_act(self.layernorm1(x.transpose(-1,-2))).transpose(-1,-2)
        x = self.sigmoid(self.layernorm2(self.sb_linear(x.transpose(1,2))).transpose(1,2))
        return x




if __name__ == '__main__':
    model = SBNet_Interleaving("snakebeta")
    print('parameters: {0}'.format(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    x = torch.zeros([1, 2, 257, 122])
    # w = model(x, x, x)
    # print(w.shape)
    from torchinfo import summary
    summary(model, input_data=(x, x, x), col_names=("output_size", "num_params", "mult_adds", "params_percent"))