import torch
gaussian_time = torch.randn(32000)

freqshape = torch.stft(
            gaussian_time,
            n_fft=512,
            hop_length=128,
            win_length=512,
            window=torch.hann_window(512, dtype=torch.float32),
            center=True,
            onesided=True,
            return_complex=True,
        )
minusfreqshape = 10*freqshape

timeistft = torch.istft(
            minusfreqshape,
            n_fft=512,
            hop_length=128,
            win_length=512,
            window=torch.hann_window(512, dtype=torch.float32),
            center=True,
            onesided=True,
        )

print(gaussian_time*10)
print(timeistft)
# print(gaussian_time+timeistft)
# print(freqshape.shape)

# gaussian_freq = 28*torch.randn([257, 251], dtype=torch.complex64)
# gaussain_freq2time = torch.istft(
#             gaussian_freq,
#             n_fft=512,
#             hop_length=128,
#             win_length=512,
#             window=torch.hann_window(512, dtype=torch.float32),
#             center=True,
#             onesided=True,
#         )
# print(gaussain_freq2time.shape)

# print(torch.mean(gaussian_time**2)**0.5)
# print(torch.mean(gaussain_freq2time**2)**0.5)