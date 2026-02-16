import numpy as np
import copy
from pathlib import Path
import torch
import torch.nn
from torch import nn
import torchaudio
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB, Resample
from torchaudio.functional import amplitude_to_DB

import sys
sys.path.append("/beegfs/work/yihuifu/urgent2024_challenge/lib/NISQA")
from nisqa.NISQA_lib import Framewise, TimeDependency, Pooling

def load_nisqa_model(model_path, device="cpu"):
    checkpoint = torch.load(model_path, map_location=torch.device(device))
    args = checkpoint["args"]

    if args["model"] == "NISQA_DIM":
        args["dim"] = True
        args["csv_mos_train"] = None  # column names hardcoded for dim models
        args["csv_mos_val"] = None
    else:
        args["dim"] = False

    if args["model"] == "NISQA_DE":
        args["double_ended"] = True
    else:
        args["double_ended"] = False
        args["csv_ref"] = None

    # Load Model
    model_args = {
        "ms_seg_length": args["ms_seg_length"],
        "ms_n_mels": args["ms_n_mels"],
        "cnn_model": args["cnn_model"],
        "cnn_c_out_1": args["cnn_c_out_1"],
        "cnn_c_out_2": args["cnn_c_out_2"],
        "cnn_c_out_3": args["cnn_c_out_3"],
        "cnn_kernel_size": args["cnn_kernel_size"],
        "cnn_dropout": args["cnn_dropout"],
        "cnn_pool_1": args["cnn_pool_1"],
        "cnn_pool_2": args["cnn_pool_2"],
        "cnn_pool_3": args["cnn_pool_3"],
        "cnn_fc_out_h": args["cnn_fc_out_h"],
        "td": args["td"],
        "td_sa_d_model": args["td_sa_d_model"],
        "td_sa_nhead": args["td_sa_nhead"],
        "td_sa_pos_enc": args["td_sa_pos_enc"],
        "td_sa_num_layers": args["td_sa_num_layers"],
        "td_sa_h": args["td_sa_h"],
        "td_sa_dropout": args["td_sa_dropout"],
        "td_lstm_h": args["td_lstm_h"],
        "td_lstm_num_layers": args["td_lstm_num_layers"],
        "td_lstm_dropout": args["td_lstm_dropout"],
        "td_lstm_bidirectional": args["td_lstm_bidirectional"],
        "td_2": args["td_2"],
        "td_2_sa_d_model": args["td_2_sa_d_model"],
        "td_2_sa_nhead": args["td_2_sa_nhead"],
        "td_2_sa_pos_enc": args["td_2_sa_pos_enc"],
        "td_2_sa_num_layers": args["td_2_sa_num_layers"],
        "td_2_sa_h": args["td_2_sa_h"],
        "td_2_sa_dropout": args["td_2_sa_dropout"],
        "td_2_lstm_h": args["td_2_lstm_h"],
        "td_2_lstm_num_layers": args["td_2_lstm_num_layers"],
        "td_2_lstm_dropout": args["td_2_lstm_dropout"],
        "td_2_lstm_bidirectional": args["td_2_lstm_bidirectional"],
        "pool": args["pool"],
        "pool_att_h": args["pool_att_h"],
        "pool_att_dropout": args["pool_att_dropout"],
    }

    if args["double_ended"]:
        model_args.update(
            {
                "de_align": args["de_align"],
                "de_align_apply": args["de_align_apply"],
                "de_fuse_dim": args["de_fuse_dim"],
                "de_fuse": args["de_fuse"],
            }
        )

    if args["model"] == "NISQA_DIM":
        model = NISQA_DIM(**model_args)
    else:
        raise NotImplementedError("Model not available")

    # Load weights
    missing_keys, unexpected_keys = model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    if missing_keys:
        print("[NISQA] missing_keys:")
        print(missing_keys)
    if unexpected_keys:
        print("[NISQA] unexpected_keys:")
        print(unexpected_keys)
    model.args = args
    model.device = device
    return model

class NISQA_Feature_Loss(nn.Module):
    def __init__(self, model, alpha=0.1):
        super().__init__()
        self.model = model
        self.alpha = alpha
        self.torchaudio_melspectrogran = MelSpectrogram(sample_rate=16000,
                                                        n_fft=model.args["ms_n_fft"],
                                                        hop_length=int(16000*model.args["ms_hop_length"]),
                                                        win_length=int(16000*model.args["ms_win_length"]),
                                                        n_mels=model.args["ms_n_mels"],
                                                        window_fn=torch.hann_window,
                                                        center=True,
                                                        pad_mode="reflect",
                                                        power=1,
                                                        f_min=0.0,
                                                        f_max=model.args["ms_fmax"],
                                                        norm ="slaney",
                                                        mel_scale="slaney")
        # self.torchaudio_amplitudetodb = AmplitudeToDB(stype="power", top_db=80.0)
        self.mseloss = torch.nn.MSELoss()
        
    def get_input_feature(self, input_wav):
        spec = self.torchaudio_melspectrogran(input_wav)
        spec = amplitude_to_DB(spec, multiplier=20, amin=1e-4, db_multiplier=0.0,  top_db=80.0) #[48, T]
        return spec

    def segment_specs(self, spec, seg_length=15, seg_hop=1, max_length=None):
        n_wins = spec.shape[-1]-(seg_length-1)
        idx1 = torch.arange(seg_length)
        idx2 = torch.arange(n_wins)
        idx3 = idx1.unsqueeze(0) + idx2.unsqueeze(1)
        # spec = spec.transpose(1,0)[idx3,:].unsqueeze(1).transpose(3,2) # [T,48]->[T',15,48]->[T', 1, 15, 48]->[T', 1, 48, 15]
        spec = spec.transpose(2,1)[:,idx3,:].unsqueeze(2).transpose(4,3)
        return spec, n_wins

    def forward(self, prediction: torch.tensor, target: torch.tensor) -> torch.tensor:
        # prediction = prediction.squeeze(0)
        # target = target.squeeze(0)

        prediction_feature, prediction_n_wins = self.segment_specs(self.get_input_feature(prediction))
        # prediction_feature = prediction_feature.unsqueeze(0) # [1, T', 1, 48, 15]
        prediction_n_wins = [torch.tensor(prediction_n_wins) for i in range(prediction.shape[0])]
        prediction_n_wins = torch.stack(prediction_n_wins, 0)

        target_feature, target_n_wins = self.segment_specs(self.get_input_feature(target))
        target_n_wins = [torch.tensor(target_n_wins) for i in range(target.shape[0])]
        target_n_wins = torch.stack(target_n_wins, 0)

        prediction_out, prediction_hidden1, prediction_hidden2 = self.model(prediction_feature, prediction_n_wins)
        target_out, target_hidden1, target_hidden2  = self.model(target_feature, target_n_wins)
        loss = (self.mseloss(prediction_hidden1, target_hidden1)+self.mseloss(prediction_hidden2, target_hidden2)) / 2 * self.alpha
        return loss


class NISQA_DIM(nn.Module):
    '''
    NISQA_DIM: The main speech quality model with speech quality dimension 
    estimation (MOS, Noisiness, Coloration, Discontinuity, and Loudness).
    The module loads the submodules for framewise modelling (e.g. CNN),
    time-dependency modelling (e.g. Self-Attention or LSTM), and pooling 
    (e.g. max-pooling or attention-pooling)                                                  
    '''         
    def __init__(self,
            ms_seg_length=15,
            ms_n_mels=48,
            
            cnn_model='adapt',
            cnn_c_out_1=16, 
            cnn_c_out_2=32,
            cnn_c_out_3=64,
            cnn_kernel_size=3, 
            cnn_dropout=0.2,
            cnn_pool_1=[24,7],
            cnn_pool_2=[12,5],
            cnn_pool_3=[6,3],  
            cnn_fc_out_h=None,     
              
            td='self_att',
            td_sa_d_model=64,
            td_sa_nhead=1,
            td_sa_pos_enc=None,
            td_sa_num_layers=2,
            td_sa_h=64,
            td_sa_dropout=0.1,
            td_lstm_h=128,
            td_lstm_num_layers=1,
            td_lstm_dropout=0,
            td_lstm_bidirectional=True,
            
            td_2='skip',
            td_2_sa_d_model=None,
            td_2_sa_nhead=None,
            td_2_sa_pos_enc=None,
            td_2_sa_num_layers=None,
            td_2_sa_h=None,
            td_2_sa_dropout=None,
            td_2_lstm_h=None,
            td_2_lstm_num_layers=None,
            td_2_lstm_dropout=None,
            td_2_lstm_bidirectional=None,               

            pool='att',
            pool_att_h=128,
            pool_att_dropout=0.1,
            
            ):
        super().__init__()
    
        self.name = 'NISQA_DIM'
        
        self.cnn = Framewise(
            cnn_model,
            ms_seg_length=ms_seg_length,
            ms_n_mels=ms_n_mels,
            c_out_1=cnn_c_out_1, 
            c_out_2=cnn_c_out_2,
            c_out_3=cnn_c_out_3,
            kernel_size=cnn_kernel_size, 
            dropout=cnn_dropout,
            pool_1=cnn_pool_1,
            pool_2=cnn_pool_2,
            pool_3=cnn_pool_3,
            fc_out_h=cnn_fc_out_h,   
            )        
        
        self.time_dependency = TimeDependency(
            input_size=self.cnn.model.fan_out,
            td=td,
            sa_d_model=td_sa_d_model,
            sa_nhead=td_sa_nhead,
            sa_pos_enc=td_sa_pos_enc,
            sa_num_layers=td_sa_num_layers,
            sa_h=td_sa_h,
            sa_dropout=td_sa_dropout,
            lstm_h=td_lstm_h,
            lstm_num_layers=td_lstm_num_layers,
            lstm_dropout=td_lstm_dropout,
            lstm_bidirectional=td_lstm_bidirectional
            )

        self.time_dependency_2 = TimeDependency(
            input_size=self.time_dependency.fan_out,
            td=td_2,
            sa_d_model=td_2_sa_d_model,
            sa_nhead=td_2_sa_nhead,
            sa_pos_enc=td_2_sa_pos_enc,
            sa_num_layers=td_2_sa_num_layers,
            sa_h=td_2_sa_h,
            sa_dropout=td_2_sa_dropout,
            lstm_h=td_2_lstm_h,
            lstm_num_layers=td_2_lstm_num_layers,
            lstm_dropout=td_2_lstm_dropout,
            lstm_bidirectional=td_2_lstm_bidirectional
            )     

        pool = Pooling(
            self.time_dependency.fan_out,
            output_size=1,
            pool=pool,
            att_h=pool_att_h,
            att_dropout=pool_att_dropout,
            )         
        
        self.pool_layers = self._get_clones(pool, 5)
        
    def _get_clones(self, module, N):
        return nn.ModuleList([copy.deepcopy(module) for i in range(N)])        

    def forward(self, x, n_wins):
        
        x = self.cnn(x, n_wins)
        x1, n_wins = self.time_dependency(x, n_wins)
        x2, n_wins = self.time_dependency_2(x1, n_wins)
        out = [mod(x2, n_wins) for mod in self.pool_layers]
        out = torch.cat(out, dim=1)

        return out, x1, x2

if __name__ == "__main__":
    nisqamodel = load_nisqa_model('/beegfs/work/yihuifu/svmlspeech/dependencies/NISQA/weights/nisqa.tar', device='cpu')
    nisqamodel.eval()
    predictwav, fs = torchaudio.load("/beegfs/work/yihuifu/open-universe-freqdomain/exp/waspaa/condoutbraunloss_condoutscorediffusionbraunloss+0.01sisnrsoftthresloss_0.005freqscoremseloss_2/waspaa_nonblindtestset_cond+score1step+condpostprocessing_T=0.3_step-01000000_inputmaxnorm/fileid_998.flac")
    targetwav, fs = torchaudio.load("/beegfs/data/shared/urgent2024_goodix/nonblindtest/clean_16k_withoutbandwidthlimitation/fileid_998.flac")
    # predictwav = torch.cat([torch.flip(predictwav, dims=[1]), predictwav], 0)
    # targetwav = torch.cat([torch.flip(targetwav, dims=[1]), targetwav], 0)
    # resampler = Resample(orig_freq=fs, new_freq=48000)
    # predictwav = resampler(predictwav)
    # targetwav = resampler(targetwav)
    nisqaloss = NISQA_Feature_Loss(nisqamodel)
    loss = nisqaloss(predictwav, targetwav)