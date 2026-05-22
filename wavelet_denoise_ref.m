function y = wavelet_denoise_ref(x, noise_ref)
    x = x(:);
    noise_ref = noise_ref(:);

    if exist('wavedec', 'file') ~= 2 || exist('waverec', 'file') ~= 2
        error('Wavelet Toolbox is required: wavedec / waverec was not found.');
    end

    wname = 'sym8';
    max_level = wmaxlev(length(x), wname);
    level = min(5, max(1, max_level));

    [C, L] = wavedec(x, level, wname);
    [Cn, Ln] = wavedec(noise_ref, level, wname);

    C_new = C;
    start_x = L(1) + 1;
    start_n = Ln(1) + 1;

    % Coefficients are ordered as cD_level, cD_(level-1), ..., cD1.
    for seg = 1:level
        len_x = L(seg + 1);
        len_n = Ln(seg + 1);
        detail_level = level - seg + 1;

        d_x = C(start_x:start_x + len_x - 1);
        d_n = Cn(start_n:start_n + len_n - 1);

        sigma_n = median(abs(d_n)) / 0.6745 + eps;
        sigma_x2 = mean(d_x.^2);
        sigma_s = sqrt(max(sigma_x2 - sigma_n^2, eps));

        bayes_thr = sigma_n^2 / sigma_s;
        universal_thr = sigma_n * sqrt(2 * log(len_x));
        thr = min(bayes_thr, 0.65 * universal_thr);

        % Low-frequency wavelet details carry vowels and pitch; protect them.
        if detail_level >= level - 1
            thr = 0.18 * thr;
        elseif detail_level >= level - 2
            thr = 0.35 * thr;
        else
            thr = 0.70 * thr;
        end

        d_x_thr = firm_threshold(d_x, thr, 2.8 * thr);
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
