clc; clear; close all;

%% =========================
% 用户参数设置
% ==========================
voice_file = 'clean_voice.wav';   % 也可以改成 clean_voice.mp3
noise_file = 'noise.wav';         % 也可以改成 noise.mp3

target_fs = 16000;                % 统一采样率
target_snr_db = 5;                % 输入信噪比，可改 0 / 5 / 10
bp_low = 100;                     % 带通下限
bp_high = 3400;                   % 带通上限
hum_freq = 50;                    % 工频干扰，国内一般 50 Hz
use_notch = true;                 % 是否使用陷波器
auto_play = true;                 % 是否自动试听

%% =========================
% 1. 读取音频
% ==========================
[voice, fs1] = audioread(voice_file);
[noise, fs2] = audioread(noise_file);

% 转为单声道
if size(voice,2) > 1
    voice = mean(voice, 2);
end
if size(noise,2) > 1
    noise = mean(noise, 2);
end

voice = voice(:);
noise = noise(:);

% 重采样到统一采样率
if fs1 ~= target_fs
    voice = resample(voice, target_fs, fs1);
end
if fs2 ~= target_fs
    noise = resample(noise, target_fs, fs2);
end
fs = target_fs;

% 归一化
voice = voice / (max(abs(voice)) + eps);
noise = noise / (max(abs(noise)) + eps);

%% =========================
% 2. 让噪声长度与语音一致
% ==========================
N = length(voice);

if length(noise) < N
    repeat_num = ceil(N / length(noise));
    noise = repmat(noise, repeat_num, 1);
end
noise = noise(1:N);

%% =========================
% 3. 生成含噪语音
% ==========================
voice_power = mean(voice.^2);
noise_power = mean(noise.^2);

scale = sqrt(voice_power / (noise_power * 10^(target_snr_db/10)));
noise_scaled = noise * scale;

noisy = voice + noise_scaled;
mix_peak = max(abs(noisy)) + eps;
noisy = noisy / mix_peak;
voice = voice / mix_peak;
noise_scaled = noise_scaled / mix_peak;

t = (0:N-1)' / fs;

%% =========================
% 4. 原始波形图
% ==========================
figure('Name','Waveforms','NumberTitle','off');
subplot(3,1,1);
plot(t, voice); grid on;
title('Clean Voice');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(3,1,2);
plot(t, noise_scaled); grid on;
title('Scaled Noise');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(3,1,3);
plot(t, noisy); grid on;
title('Noisy Voice');
xlabel('Time (s)'); ylabel('Amplitude');

drawnow;

%% =========================
% 5. 频谱图
% ==========================
plot_spectrum(voice, fs, 'Spectrum of Clean Voice');
plot_spectrum(noise_scaled, fs, 'Spectrum of Noise');
plot_spectrum(noisy, fs, 'Spectrum of Noisy Voice');

drawnow;

%% =========================
% 6. 方法一：带通滤波
% ==========================
[b_bp, a_bp] = butter(3, [bp_low bp_high] / (fs/2), 'bandpass');
filtered_bp = filtfilt(b_bp, a_bp, noisy);

% 可选：再加 50 Hz 陷波
if use_notch
    wo = hum_freq / (fs/2);
    bw = wo / 35;   % Q≈35
    try
        [b_notch, a_notch] = iirnotch(wo, bw);
    catch
        f1 = max(1, hum_freq - 1);
        f2 = min(fs/2 - 1, hum_freq + 1);
        [b_notch, a_notch] = butter(2, [f1 f2] / (fs/2), 'stop');
    end
    filtered_bp_notch = filtfilt(b_notch, a_notch, filtered_bp);
else
    filtered_bp_notch = filtered_bp;
end

bp_peak = max(abs(filtered_bp_notch)) + eps;
if bp_peak > 1
    filtered_bp_notch = filtered_bp_notch / bp_peak;
end

% 长度保险统一
if length(filtered_bp_notch) > N
    filtered_bp_notch = filtered_bp_notch(1:N);
elseif length(filtered_bp_notch) < N
    filtered_bp_notch = [filtered_bp_notch; zeros(N - length(filtered_bp_notch), 1)];
end

%% =========================
% 7. 方法二：频谱减法
% ==========================
specsub_out = spectral_subtraction(noisy, noise_scaled, fs);
ss_peak = max(abs(specsub_out)) + eps;
if ss_peak > 1
    specsub_out = specsub_out / ss_peak;
end

% 关键修复：强制长度与原始语音一致，避免 plot 报错
if length(specsub_out) > N
    specsub_out = specsub_out(1:N);
elseif length(specsub_out) < N
    specsub_out = [specsub_out; zeros(N - length(specsub_out), 1)];
end

%% =========================
% 8. 结果频谱图
% ==========================
plot_spectrum(filtered_bp_notch, fs, 'Spectrum after Bandpass + Notch');
plot_spectrum(specsub_out, fs, 'Spectrum after Spectral Subtraction');

drawnow;

%% =========================
% 9. 对比波形图
% ==========================
figure('Name','Compare Waveforms','NumberTitle','off');
subplot(3,1,1);
plot(t, noisy); grid on;
title('Noisy Voice');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(3,1,2);
plot(t, filtered_bp_notch); grid on;
title('Bandpass + Notch Result');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(3,1,3);
plot(t, specsub_out); grid on;
title('Spectral Subtraction Result');
xlabel('Time (s)'); ylabel('Amplitude');

drawnow;

%% =========================
% 10. 计算 SNR
% ==========================
snr_in = calc_snr(voice, noisy - voice);
snr_bp = calc_snr(voice, filtered_bp_notch - voice);
snr_ss = calc_snr(voice, specsub_out - voice);

fprintf('\n==============================\n');
fprintf('Input SNR                 = %.2f dB\n', snr_in);
fprintf('Bandpass+Notch Output SNR = %.2f dB\n', snr_bp);
fprintf('Spectral Subtraction SNR  = %.2f dB\n', snr_ss);
fprintf('==============================\n\n');

%% =========================
% 11. 保存结果音频
% ==========================
if ~exist('results', 'dir')
    mkdir('results');
end

audiowrite('results/noisy.wav', noisy, fs);
audiowrite('results/bandpass_notch.wav', filtered_bp_notch, fs);
audiowrite('results/specsub.wav', specsub_out, fs);

disp('结果音频已保存到 results 文件夹。');

%% =========================
% 12. 自动试听
% ==========================
if auto_play
    try
        disp('试听 1/4：干净语音');
        soundsc(voice, fs);
        pause(length(voice)/fs + 1);

        disp('试听 2/4：含噪语音');
        soundsc(noisy, fs);
        pause(length(noisy)/fs + 1);

        disp('试听 3/4：带通+陷波结果');
        soundsc(filtered_bp_notch, fs);
        pause(length(filtered_bp_notch)/fs + 1);

        disp('试听 4/4：频谱减法结果');
        soundsc(specsub_out, fs);
        pause(length(specsub_out)/fs + 1);
    catch ME
        warning('试听失败：%s', ME.message);
    end
end
