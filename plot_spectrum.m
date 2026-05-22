
function plot_spectrum(x, fs, fig_title)
    x = x(:);
    N = length(x);

    Nfft = 2^nextpow2(N);
    X = fft(x, Nfft);
    f = (0:Nfft-1) * (fs / Nfft);
    mag = abs(X) / N;

    figure('Name', fig_title, 'NumberTitle', 'off');
    plot(f(1:Nfft/2), mag(1:Nfft/2), 'LineWidth', 1);
    grid on;
    title(fig_title);
    xlabel('Frequency (Hz)');
    ylabel('Magnitude');
end