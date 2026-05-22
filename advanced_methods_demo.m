clc; clear; close all;

%% User parameters
voice_file = 'clean_voice.wav';
noise_file = 'noise.wav';
target_fs = 16000;
target_snr_db = 5;
auto_play = true;
if strcmp(getenv('NO_PLAY'), '1')
    auto_play = false;
end

anc_filter_len = 128;
lms_mu = 0.003;
nlms_mu = 0.35;
kalman_ar_order = 10;

%% 1. Read audio
[voice, fs1] = audioread(voice_file);
[noise, fs2] = audioread(noise_file);

if size(voice, 2) > 1
    voice = mean(voice, 2);
end
if size(noise, 2) > 1
    noise = mean(noise, 2);
end

voice = voice(:);
noise = noise(:);

if fs1 ~= target_fs
    voice = resample(voice, target_fs, fs1);
end
if fs2 ~= target_fs
    noise = resample(noise, target_fs, fs2);
end
fs = target_fs;

voice = normalize_audio(voice);
noise = normalize_audio(noise);

%% 2. Match noise length
N = length(voice);
if length(noise) < N
    noise = repmat(noise, ceil(N / length(noise)), 1);
end
noise = noise(1:N);

%% 3. Generate noisy speech
voice_power = mean(voice.^2);
noise_power = mean(noise.^2);
scale = sqrt(voice_power / (noise_power * 10^(target_snr_db / 10)));
noise_scaled = noise * scale;

noisy = voice + noise_scaled;
mix_peak = max(abs(noisy)) + eps;
noisy = noisy / mix_peak;
voice = voice / mix_peak;
noise_scaled = noise_scaled / mix_peak;

t = (0:N-1)' / fs;

%% 4. Existing methods
logmmse_out = logmmse_denoise(noisy, noise_scaled, fs);
logmmse_out = match_len(limit_audio(logmmse_out), N);

wavelet_out = wavelet_denoise_ref(noisy, noise_scaled);
wavelet_out = match_len(limit_audio(wavelet_out), N);

%% 5. Adaptive noise cancellation: LMS / NLMS
[lms_out, lms_noise_est] = anc_lms_denoise(noisy, noise_scaled, anc_filter_len, lms_mu);
lms_out = match_len(limit_audio(lms_out), N);
lms_noise_est = match_len(lms_noise_est, N);

[nlms_out, nlms_noise_est] = anc_nlms_denoise(noisy, noise_scaled, anc_filter_len, nlms_mu);
nlms_out = match_len(limit_audio(nlms_out), N);
nlms_noise_est = match_len(nlms_noise_est, N);

%% 6. AR model Kalman filter
kalman_out = ar_kalman_denoise(noisy, noise_scaled, kalman_ar_order);
kalman_out = match_len(limit_audio(kalman_out), N);

%% 7. SNR calculation
snr_in = calc_snr(voice, noisy - voice);
snr_log = calc_snr(voice, logmmse_out - voice);
snr_wav = calc_snr(voice, wavelet_out - voice);
snr_lms = calc_snr(voice, lms_out - voice);
snr_nlms = calc_snr(voice, nlms_out - voice);
snr_kalman = calc_snr(voice, kalman_out - voice);

fprintf('\n==============================\n');
fprintf('Input SNR            = %.2f dB\n', snr_in);
fprintf('Log-MMSE Output SNR  = %.2f dB\n', snr_log);
fprintf('Wavelet Output SNR   = %.2f dB\n', snr_wav);
fprintf('LMS ANC Output SNR   = %.2f dB\n', snr_lms);
fprintf('NLMS ANC Output SNR  = %.2f dB\n', snr_nlms);
fprintf('AR-Kalman Output SNR = %.2f dB\n', snr_kalman);
fprintf('==============================\n\n');

%% 8. Waveform comparison
figure('Name', 'Advanced Denoising Compare', 'NumberTitle', 'off');

subplot(6, 1, 1);
plot(t, voice); grid on;
title('Clean Voice');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(6, 1, 2);
plot(t, noisy); grid on;
title('Noisy Voice');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(6, 1, 3);
plot(t, logmmse_out); grid on;
title('Log-MMSE Result');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(6, 1, 4);
plot(t, wavelet_out); grid on;
title('Wavelet Threshold Result');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(6, 1, 5);
plot(t, nlms_out); grid on;
title('NLMS ANC Result');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(6, 1, 6);
plot(t, kalman_out); grid on;
title('AR-Kalman Result');
xlabel('Time (s)'); ylabel('Amplitude');

drawnow;

figure('Name', 'ANC Noise Estimates', 'NumberTitle', 'off');
subplot(3, 1, 1);
plot(t, noise_scaled); grid on;
title('Reference Noise');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(3, 1, 2);
plot(t, lms_noise_est); grid on;
title('LMS Estimated Noise');
xlabel('Time (s)'); ylabel('Amplitude');

subplot(3, 1, 3);
plot(t, nlms_noise_est); grid on;
title('NLMS Estimated Noise');
xlabel('Time (s)'); ylabel('Amplitude');

drawnow;

%% 9. Spectrum comparison
if exist('plot_spectrum', 'file') == 2
    plot_spectrum(noisy, fs, 'Spectrum of Noisy Voice');
    plot_spectrum(logmmse_out, fs, 'Spectrum after Log-MMSE');
    plot_spectrum(wavelet_out, fs, 'Spectrum after Wavelet Denoising');
    plot_spectrum(lms_out, fs, 'Spectrum after LMS ANC');
    plot_spectrum(nlms_out, fs, 'Spectrum after NLMS ANC');
    plot_spectrum(kalman_out, fs, 'Spectrum after AR-Kalman');
end

%% 10. Save results
if ~exist('results_adv', 'dir')
    mkdir('results_adv');
end

audiowrite('results_adv/noisy.wav', noisy, fs);
audiowrite('results_adv/logmmse.wav', logmmse_out, fs);
audiowrite('results_adv/wavelet.wav', wavelet_out, fs);
audiowrite('results_adv/anc_lms.wav', lms_out, fs);
audiowrite('results_adv/anc_nlms.wav', nlms_out, fs);
audiowrite('results_adv/ar_kalman.wav', kalman_out, fs);

disp('Results saved to results_adv folder.');

%% 11. Listen
if auto_play
    try
        play_clip(noisy, fs, '1/6 Noisy voice');
        play_clip(logmmse_out, fs, '2/6 Log-MMSE');
        play_clip(wavelet_out, fs, '3/6 Wavelet threshold');
        play_clip(lms_out, fs, '4/6 LMS ANC');
        play_clip(nlms_out, fs, '5/6 NLMS ANC');
        play_clip(kalman_out, fs, '6/6 AR-Kalman');
    catch ME
        msg = ME.message;
        warning('Playback failed: %s', msg);
    end
end

function y = normalize_audio(x)
    x = x(:);
    y = x / (max(abs(x)) + eps);
end

function y = limit_audio(x)
    x = x(:);
    peak = max(abs(x)) + eps;
    if peak > 1
        y = x / peak;
    else
        y = x;
    end
end

function y = match_len(x, N)
    x = x(:);
    if length(x) > N
        y = x(1:N);
    elseif length(x) < N
        y = [x; zeros(N - length(x), 1)];
    else
        y = x;
    end
end

function play_clip(x, fs, label)
    disp(['Playing ', label]);
    soundsc(x, fs);
    pause(length(x) / fs + 1);
end
