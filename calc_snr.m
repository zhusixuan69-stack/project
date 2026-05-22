function snr_db = calc_snr(signal, noise)
    signal = signal(:);
    noise = noise(:);

    N = min(length(signal), length(noise));
    signal = signal(1:N);
    noise = noise(1:N);

    snr_db = 10 * log10(sum(signal.^2) / (sum(noise.^2) + eps));
end