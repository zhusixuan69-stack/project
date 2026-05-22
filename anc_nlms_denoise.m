function [y, noise_est, w] = anc_nlms_denoise(x, noise_ref, filter_len, mu)
    x = x(:);
    noise_ref = noise_ref(:);

    if nargin < 3 || isempty(filter_len)
        filter_len = 128;
    end
    if nargin < 4 || isempty(mu)
        mu = 0.35;
    end

    N = length(x);
    if length(noise_ref) < N
        noise_ref = repmat(noise_ref, ceil(N / length(noise_ref)), 1);
    end
    noise_ref = noise_ref(1:N);

    w = zeros(filter_len, 1);
    u = zeros(filter_len, 1);
    y = zeros(N, 1);
    noise_est = zeros(N, 1);
    leakage = 1e-5;
    delta = 1e-6;

    for n = 1:N
        u = [noise_ref(n); u(1:end-1)];
        noise_est(n) = w' * u;
        y(n) = x(n) - noise_est(n);
        norm_u = delta + u' * u;
        w = (1 - leakage) * w + (mu / norm_u) * y(n) * u;
    end
end
