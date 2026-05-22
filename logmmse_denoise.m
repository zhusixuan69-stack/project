function y = logmmse_denoise(x, noise_ref, fs)
    x = x(:);
    noise_ref = noise_ref(:);

    %% 参数
    frame_len = round(0.02 * fs);     % 20 ms
    hop = round(frame_len / 2);       % 50% overlap
    nfft = 2^nextpow2(frame_len);
    win = hamming(frame_len, 'periodic');

    alpha_dd = 0.98;                  % decision-directed 系数
    min_xi = 10^(-25/10);             % 先验SNR下限，约 -25 dB

    %% 1. 用噪声参考估计噪声功率谱
    noise_len = length(noise_ref);
    num_noise_frames = max(1, ceil((noise_len - frame_len)/hop) + 1);
    pad_noise_len = (num_noise_frames - 1) * hop + frame_len - noise_len;
    noise_pad = [noise_ref; zeros(max(0, pad_noise_len), 1)];

    noise_psd_acc = zeros(nfft, 1);

    for k = 1:num_noise_frames
        idx1 = (k-1)*hop + 1;
        idx2 = idx1 + frame_len - 1;

        frame_n = noise_pad(idx1:idx2) .* win;
        Nspec = fft(frame_n, nfft);

        noise_psd_acc = noise_psd_acc + abs(Nspec).^2;
    end

    noise_psd = noise_psd_acc / num_noise_frames;
    noise_psd = max(noise_psd, 1e-12);

    %% 2. 对含噪语音逐帧做 Log-MMSE
    x_len = length(x);
    num_frames = max(1, ceil((x_len - frame_len)/hop) + 1);
    pad_x_len = (num_frames - 1) * hop + frame_len - x_len;
    x_pad = [x; zeros(max(0, pad_x_len), 1)];

    y_acc = zeros(length(x_pad), 1);
    win_acc = zeros(length(x_pad), 1);

    prev_clean_mag2 = noise_psd;   % 初始决策导向项

    for k = 1:num_frames
        idx1 = (k-1)*hop + 1;
        idx2 = idx1 + frame_len - 1;

        frame_x = x_pad(idx1:idx2) .* win;
        Xspec = fft(frame_x, nfft);

        magX2 = abs(Xspec).^2;
        phaseX = angle(Xspec);

        % 后验SNR
        gamma = magX2 ./ noise_psd;
        gamma = max(gamma, 1e-12);

        % 决策导向法估计先验SNR
        xi = alpha_dd * (prev_clean_mag2 ./ noise_psd) + (1 - alpha_dd) * max(gamma - 1, 0);
        xi = max(xi, min_xi);

        % Log-MMSE 增益
        v = (xi ./ (1 + xi)) .* gamma;
        v = max(v, 1e-12);

        G = (xi ./ (1 + xi)) .* exp(0.5 * expint(v));
        G = min(G, 1);   % 防止增益过大

        S_hat_mag = G .* sqrt(magX2);
        prev_clean_mag2 = S_hat_mag.^2;

        Yspec = S_hat_mag .* exp(1j * phaseX);

        y_frame = real(ifft(Yspec, nfft));
        y_frame = y_frame(1:frame_len);

        y_acc(idx1:idx2) = y_acc(idx1:idx2) + y_frame .* win;
        win_acc(idx1:idx2) = win_acc(idx1:idx2) + win.^2;
    end

    %% 3. 重叠相加归一化
    nz = win_acc > 1e-10;
    y_acc(nz) = y_acc(nz) ./ win_acc(nz);

    y = y_acc(1:x_len);
end