function y = spectral_subtraction(x, noise_ref, fs)
    x = x(:);
    noise_ref = noise_ref(:);

    frame_len = round(0.032 * fs);
    hop = round(frame_len / 4);
    nfft = 2^nextpow2(frame_len);
    win = sqrt(hann(frame_len, 'periodic'));

    noise_mag = estimate_noise_mag(noise_ref, frame_len, hop, nfft, win);
    noise_mag = smooth_frequency(noise_mag, 5);
    noise_mag = max(noise_mag, 1e-8);

    x_len = length(x);
    num_frames = max(1, ceil((x_len - frame_len) / hop) + 1);
    pad_x_len = (num_frames - 1) * hop + frame_len - x_len;
    x_pad = [x; zeros(max(0, pad_x_len), 1)];

    y_acc = zeros(length(x_pad), 1);
    win_acc = zeros(length(x_pad), 1);
    prev_gain = [];

    for k = 1:num_frames
        idx1 = (k - 1) * hop + 1;
        idx2 = idx1 + frame_len - 1;

        frame_x = x_pad(idx1:idx2) .* win;
        Xspec = fft(frame_x, nfft);
        magX = abs(Xspec);
        phaseX = angle(Xspec);

        post_snr_db = 20 * log10(mean(magX) / (mean(noise_mag) + eps) + eps);
        over_sub = 0.60 + 0.80 * max(0, min(1, (12 - post_snr_db) / 12));
        spectral_floor = 0.12 + 0.03 * max(0, min(1, post_snr_db / 12));

        clean_mag = magX - over_sub * noise_mag;
        clean_mag = max(clean_mag, spectral_floor * noise_mag);
        clean_mag = min(clean_mag, magX);

        gain = clean_mag ./ (magX + eps);
        gain = smooth_frequency(gain, 5);
        if ~isempty(prev_gain)
            gain = 0.62 * prev_gain + 0.38 * gain;
        end
        prev_gain = gain;

        Yspec = (gain .* magX) .* exp(1j * phaseX);
        y_frame = real(ifft(Yspec, nfft));
        y_frame = y_frame(1:frame_len);

        y_acc(idx1:idx2) = y_acc(idx1:idx2) + y_frame .* win;
        win_acc(idx1:idx2) = win_acc(idx1:idx2) + win.^2;
    end

    nz = win_acc > 1e-10;
    y_acc(nz) = y_acc(nz) ./ win_acc(nz);
    y = y_acc(1:x_len);
    y = 0.80 * y + 0.20 * x;
end

function noise_mag = estimate_noise_mag(noise_ref, frame_len, hop, nfft, win)
    noise_len = length(noise_ref);
    num_noise_frames = max(1, ceil((noise_len - frame_len) / hop) + 1);
    pad_noise_len = (num_noise_frames - 1) * hop + frame_len - noise_len;
    noise_pad = [noise_ref; zeros(max(0, pad_noise_len), 1)];

    noise_mag_acc = zeros(nfft, 1);
    for k = 1:num_noise_frames
        idx1 = (k - 1) * hop + 1;
        idx2 = idx1 + frame_len - 1;
        frame_n = noise_pad(idx1:idx2) .* win;
        Nspec = fft(frame_n, nfft);
        noise_mag_acc = noise_mag_acc + abs(Nspec);
    end

    noise_mag = noise_mag_acc / num_noise_frames;
end

function z = smooth_frequency(z, span)
    if span <= 1
        return;
    end

    kernel = ones(span, 1) / span;
    z = conv(z, kernel, 'same');
end
