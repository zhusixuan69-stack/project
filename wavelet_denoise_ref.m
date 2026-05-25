function y = wavelet_denoise_ref(x, noise_ref)
    x = x(:);
    noise_ref = noise_ref(:);

    if exist('wavedec', 'file') ~= 2 || exist('waverec', 'file') ~= 2
        error('Wavelet Toolbox is required: wavedec / waverec was not found.');
    end

    if isempty(noise_ref)
        noise_ref = x;
    end
    if length(noise_ref) < length(x)
        noise_ref = repmat(noise_ref, ceil(length(x) / length(noise_ref)), 1);
    end
    noise_ref = noise_ref(1:length(x));

    wname = 'sym8';
    max_level = wmaxlev(length(x), wname);
    level = min(6, max(1, max_level));

    % Cycle spinning reduces pseudo-Gibbs artifacts and makes white-noise
    % suppression smoother than a single decimated DWT pass.
    shifts = unique(round(linspace(0, 96, 7)));
    y_acc = zeros(size(x));

    for i = 1:length(shifts)
        s = shifts(i);
        x_shift = circshift(x, s);
        n_shift = circshift(noise_ref, s);
        y_shift = wavelet_denoise_once(x_shift, n_shift, level, wname);
        y_acc = y_acc + circshift(y_shift, -s);
    end

    y = y_acc / length(shifts);

    % Preserve a little unprocessed signal to avoid over-smoothing consonants.
    y = 0.94 * y + 0.06 * x;
    y = y(:);
    y = y(1:length(x));
end

function y = wavelet_denoise_once(x, noise_ref, level, wname)
    [C, L] = wavedec(x, level, wname);
    [Cn, Ln] = wavedec(noise_ref, level, wname);

    C_new = C;
    start_x = L(1) + 1;
    start_n = Ln(1) + 1;

    finest_start = sum(Ln(1:end-2)) + 1;
    finest_len = Ln(end-1);
    finest_noise = Cn(finest_start:finest_start + finest_len - 1);
    sigma_global = median(abs(finest_noise)) / 0.6745 + eps;

    % Coefficients are ordered as cD_level, cD_(level-1), ..., cD1.
    for seg = 1:level
        len_x = L(seg + 1);
        len_n = Ln(seg + 1);
        detail_level = level - seg + 1;

        d_x = C(start_x:start_x + len_x - 1);
        d_n = Cn(start_n:start_n + len_n - 1);

        sigma_level = median(abs(d_n)) / 0.6745 + eps;
        sigma_n = max(sigma_level, 0.85 * sigma_global);

        sigma_x2 = mean(d_x.^2);
        sigma_s = sqrt(max(sigma_x2 - sigma_n^2, eps));

        bayes_thr = sigma_n^2 / sigma_s;
        universal_thr = sigma_n * sqrt(2 * log(len_x));
        thr = min(max(bayes_thr, 0.35 * universal_thr), 0.95 * universal_thr);

        % White noise is strongest perceptually in high-frequency details.
        % cD1/cD2 are suppressed most; low-frequency speech structure is kept.
        if detail_level <= 1
            strength = 1.35;
        elseif detail_level == 2
            strength = 1.15;
        elseif detail_level == 3
            strength = 0.90;
        elseif detail_level == 4
            strength = 0.62;
        else
            strength = 0.30;
        end
        thr = strength * thr;

        d_x_thr = firm_threshold(d_x, thr, 2.6 * thr);
        C_new(start_x:start_x + len_x - 1) = d_x_thr;

        start_x = start_x + len_x;
        start_n = start_n + len_n;
    end

    y = waverec(C_new, L, wname);
    y = y(:);
    y = y(1:length(x));
end

function y = firm_threshold(x, t1, t2)
    if t1 <= 0
        y = x;
        return;
    end

    t2 = max(t2, t1 + eps);
    ax = abs(x);
    y = zeros(size(x));

    keep = ax >= t2;
    shrink = ax > t1 & ax < t2;

    y(keep) = x(keep);
    y(shrink) = sign(x(shrink)) .* t2 .* (ax(shrink) - t1) ./ (t2 - t1);
end
