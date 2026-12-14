%% static_bias_variability_with_extrinsics.m
% Static validation: OptiTrack (GT) vs DeepTag (estimated)
% IMPORTANT: DeepTag tvec is in CAMERA frame. Must transform to OptiTrack frame:
%   pO = R_OC * pC + t_OC
%
% Outputs per ID:
%  - mean XYZ (OT, DT)
%  - repeatability (std) OT and DT
%  - bias vector (DT-OT) [mm]
%  - static error norm stats [mm]
%  - Q1 plots saved @300dpi

clear; clc; close all;

%% ======================= USER PATHS =======================
OT_files = {
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\709029661_OT.xlsx"
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\5788658381_OT.xlsx"
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\8117912230_OT.xlsx"
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\16155626300_OT.xlsx"
};

DT_files = {
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\709029661.csv"
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\5788658381.csv"
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\8117912230.csv"
 "C:\Users\PC VISION\OneDrive - Università della Calabria\PHD\Prof. Francesco Picariello\code\test_deep\freq25\16155626300.csv"
};

IDs = ["709029661","5788658381","8117912230","16155626300"];

outDir = fullfile(pwd, "static_results_out");
if ~exist(outDir,"dir"), mkdir(outDir); end

%% ======================= SETTINGS =======================
% DeepTag CSV format in your files:
% col1=frame, col2=tx, col3=ty, col4=tz, col5..7 rotation
DT_POS_COLS = [2 3 4];

% Static window trimming (to remove initial/ending disturbances)
USE_STABLE_WINDOW = true;
TRIM_PCT = 0.10;

% Percentile for reporting
PCTL = 95;

%% ======================= EXTRINSICS =======================
% Camera -> OptiTrack transform from your calibration (paste YOUR values)
% Example from your earlier step 9.1 (replace if different session/camera pose):
R_OC = [ 0.90946659 -0.09707749 -0.40428514;
         0.36355379  0.65747660  0.65996451;
         0.20174033 -0.74719507  0.63324589 ];

t_OC = [-0.61470108; 0.48529107; -2.45695371];  % meters (3x1)

% ---------- OPTIONAL CAMERA AXIS FIX ----------
% Many CV pipelines output camera coordinates in a different convention.
% If after applying R_OC,t_OC you STILL see huge bias, enable one of these.
APPLY_AXIS_FIX = false;

% Choose one axis fix option if needed:
% Option 0: no change
% Option 1: swap Y and Z
% Option 2: swap X and Y
% Option 3: flip Y
% Option 4: flip Z
AXIS_FIX_OPTION = 0;

%% ======================= SUMMARY TABLE =======================
summary = table('Size',[numel(IDs), 20], ...
    'VariableTypes',["string","double","double","double","double","double","double","double","double","double", ...
                     "double","double","double","double","double","double","double","double","double","double"], ...
    'VariableNames',["id", ...
    "OT_mean_x_m","OT_mean_y_m","OT_mean_z_m","OT_std_x_m","OT_std_y_m","OT_std_z_m", ...
    "DT_mean_x_m","DT_mean_y_m","DT_mean_z_m","DT_std_x_m","DT_std_y_m","DT_std_z_m", ...
    "bias_x_mm","bias_y_mm","bias_z_mm","bias_norm_mm", ...
    "err_mean_mm","err_rmse_mm","err_p95_mm"]);

all_bias_norm = zeros(numel(IDs),1);
all_rep_DT = zeros(numel(IDs),1);
all_rep_OT = zeros(numel(IDs),1);

%% ======================= MAIN LOOP =======================
for i = 1:numel(IDs)
    fprintf("\n=== Static analysis for ID %s ===\n", IDs(i));

    % ---------- Load OptiTrack OT.xlsx ----------
    [tOT, xOT, yOT, zOT] = loadOptiTrack_XYZ(OT_files{i});  % meters

    % ---------- Load DeepTag CSV ----------
    DT = readmatrix(DT_files{i}); % numeric
    xDT = DT(:, DT_POS_COLS(1));
    yDT = DT(:, DT_POS_COLS(2));
    zDT = DT(:, DT_POS_COLS(3));

    % Ensure column vectors
    xOT=xOT(:); yOT=yOT(:); zOT=zOT(:);
    xDT=xDT(:); yDT=yDT(:); zDT=zDT(:);

    % Remove NaNs
    okOT = isfinite(xOT)&isfinite(yOT)&isfinite(zOT);
    xOT=xOT(okOT); yOT=yOT(okOT); zOT=zOT(okOT);

    okDT = isfinite(xDT)&isfinite(yDT)&isfinite(zDT);
    xDT=xDT(okDT); yDT=yDT(okDT); zDT=zDT(okDT);

    % ---------- Optional stable trimming ----------
    if USE_STABLE_WINDOW
        [xOT,yOT,zOT] = trimWindow(xOT,yOT,zOT, TRIM_PCT);
        [xDT,yDT,zDT] = trimWindow(xDT,yDT,zDT, TRIM_PCT);
    end

    % ---------- APPLY AXIS FIX (if needed) ----------
    if APPLY_AXIS_FIX
        [xDT, yDT, zDT] = axisFix(xDT,yDT,zDT, AXIS_FIX_OPTION);
    end

    % ---------- Transform DeepTag camera->OptiTrack ----------
    PdtC = [xDT yDT zDT]';                % 3xN
    PdtO = (R_OC * PdtC) + t_OC;          % 3xN
    xDT_O = PdtO(1,:)';
    yDT_O = PdtO(2,:)';
    zDT_O = PdtO(3,:)';

    % ---------- Compute static means & stds ----------
    muOT = [mean(xOT) mean(yOT) mean(zOT)];
    sdOT = [std(xOT)  std(yOT)  std(zOT)];

    muDT = [mean(xDT_O) mean(yDT_O) mean(zDT_O)];
    sdDT = [std(xDT_O)  std(yDT_O)  std(zDT_O)];

    repOT = 1000*norm(sdOT); % mm
    repDT = 1000*norm(sdDT); % mm

    % ---------- Bias (DT - OT) ----------
    bias_m  = muDT - muOT;     % meters
    bias_mm = 1000*bias_m;     % mm
    bias_norm_mm = norm(bias_mm);

    % ---------- Error norm distribution (static) ----------
    % Compare each DeepTag sample to OptiTrack mean (GT)
    ex = xDT_O - muOT(1);
    ey = yDT_O - muOT(2);
    ez = zDT_O - muOT(3);
    err_norm_mm = 1000*sqrt(ex.^2 + ey.^2 + ez.^2);

    err_mean_mm = mean(err_norm_mm);
    err_rmse_mm = sqrt(mean(err_norm_mm.^2));
    err_p95_mm  = prctile(err_norm_mm, PCTL);

    % ---------- Save to summary ----------
    summary.id(i)=IDs(i);

    summary.OT_mean_x_m(i)=muOT(1); summary.OT_mean_y_m(i)=muOT(2); summary.OT_mean_z_m(i)=muOT(3);
    summary.OT_std_x_m(i)=sdOT(1);  summary.OT_std_y_m(i)=sdOT(2);  summary.OT_std_z_m(i)=sdOT(3);

    summary.DT_mean_x_m(i)=muDT(1); summary.DT_mean_y_m(i)=muDT(2); summary.DT_mean_z_m(i)=muDT(3);
    summary.DT_std_x_m(i)=sdDT(1);  summary.DT_std_y_m(i)=sdDT(2);  summary.DT_std_z_m(i)=sdDT(3);

    summary.bias_x_mm(i)=bias_mm(1);
    summary.bias_y_mm(i)=bias_mm(2);
    summary.bias_z_mm(i)=bias_mm(3);
    summary.bias_norm_mm(i)=bias_norm_mm;

    summary.err_mean_mm(i)=err_mean_mm;
    summary.err_rmse_mm(i)=err_rmse_mm;
    summary.err_p95_mm(i)=err_p95_mm;

    all_bias_norm(i)=bias_norm_mm;
    all_rep_DT(i)=repDT;
    all_rep_OT(i)=repOT;

    % ---------- Console output ----------
    fprintf("OptiTrack mean [m] : [%.6f %.6f %.6f]\n", muOT);
    fprintf("DeepTag (in OT) [m]: [%.6f %.6f %.6f]\n", muDT);
    fprintf("Bias (DT-OT) [mm]  : [%.3f %.3f %.3f], ||b||=%.3f\n", bias_mm, bias_norm_mm);
    fprintf("Repeatability ||std|| [mm]  OT=%.3f   DT=%.3f\n", repOT, repDT);
    fprintf("Static error norm [mm] mean=%.3f  RMSE=%.3f  P95=%.3f\n", ...
        err_mean_mm, err_rmse_mm, err_p95_mm);

    % ---------- FIG 1: de-meaned stability ----------
    fig = figure('Color','w','Position',[120 120 1050 600]);
    tiledlayout(3,1,'TileSpacing','compact','Padding','compact');

    nexttile; plot(1000*(xOT-muOT(1)),'LineWidth',1.2); hold on;
             plot(1000*(xDT_O-muDT(1)),'LineWidth',1.2);
             grid on; ylabel('\DeltaX (mm)');
             title("ID "+IDs(i)+" — Static stability (de-meaned)");
             legend("OptiTrack X","DeepTag X (mapped)","Location","best");

    nexttile; plot(1000*(yOT-muOT(2)),'LineWidth',1.2); hold on;
             plot(1000*(yDT_O-muDT(2)),'LineWidth',1.2);
             grid on; ylabel('\DeltaY (mm)');
             legend("OptiTrack Y","DeepTag Y (mapped)","Location","best");

    nexttile; plot(1000*(zOT-muOT(3)),'LineWidth',1.2); hold on;
             plot(1000*(zDT_O-muDT(3)),'LineWidth',1.2);
             grid on; ylabel('\DeltaZ (mm)'); xlabel('Sample index');
             legend("OptiTrack Z","DeepTag Z (mapped)","Location","best");

    exportgraphics(fig, fullfile(outDir, "Static_Stability_"+IDs(i)+".png"), 'Resolution',300);
    close(fig);

    % ---------- FIG 2: error norm PDF ----------
    fig2 = figure('Color','w','Position',[120 120 900 420]);
    histogram(err_norm_mm, 30, 'Normalization','pdf'); grid on;
    xline(err_p95_mm,'--','LineWidth',1.2);
    title("ID "+IDs(i)+" — Static error norm PDF");
    xlabel('||e|| (mm)'); ylabel('PDF');
    exportgraphics(fig2, fullfile(outDir, "Static_ErrorPDF_"+IDs(i)+".png"), 'Resolution',300);
    close(fig2);

end

%% ---------- Save summary ----------
disp(summary);
writetable(summary, fullfile(outDir, "static_summary_metrics.csv"));

% Across-ID summary plot
figS = figure('Color','w','Position',[120 120 1050 420]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

nexttile;
bar(all_bias_norm); grid on;
set(gca,'XTickLabel',IDs);
ylabel('||bias|| (mm)'); title('Bias magnitude (static)');

nexttile;
bar([all_rep_OT(:), all_rep_DT(:)]); grid on;
set(gca,'XTickLabel',IDs);
ylabel('Repeatability ||std|| (mm)'); title('Repeatability (static)');
legend('OptiTrack','DeepTag','Location','best');

exportgraphics(figS, fullfile(outDir, "Static_Summary_Bias_Repeatability.png"), 'Resolution',300);

fprintf("\nDONE. Results saved in: %s\n", outDir);

%% ===================== FUNCTIONS =====================

function [t, x, y, z] = loadOptiTrack_XYZ(xlsxPath)
% Reads OptiTrack export with metadata rows then numeric:
% Frame | Time (Seconds) | X | Y | Z

raw = readcell(xlsxPath);

hdrRow = [];
for r = 1:size(raw,1)
    if (ischar(raw{r,1}) || isstring(raw{r,1})) && (ischar(raw{r,2}) || isstring(raw{r,2}))
        if string(raw{r,1})=="Frame" && string(raw{r,2})=="Time (Seconds)"
            hdrRow = r;
            break;
        end
    end
end
assert(~isempty(hdrRow), "Header row 'Frame | Time (Seconds) | X | Y | Z' not found.");

data = raw(hdrRow+1:end, 1:5);
M = nan(size(data));

for k=1:numel(data)
    v = data{k};
    if isnumeric(v)
        M(k) = v;
    else
        M(k) = str2double(string(v));
    end
end
M = reshape(M, size(data));

t = M(:,2);
x = M(:,3); y = M(:,4); z = M(:,5);

% OT likely exports in mm -> convert to meters
if median(abs(x), 'omitnan') > 10
    x=x/1000; y=y/1000; z=z/1000;
end
end

function [x,y,z] = trimWindow(x,y,z, trimPct)
n = numel(x);
k = floor(n*trimPct);
if n > (2*k+5)
    x = x(k+1:end-k);
    y = y(k+1:end-k);
    z = z(k+1:end-k);
end
end

function [x2,y2,z2] = axisFix(x,y,z,opt)
% opt = 0 no change
% 1 swap Y and Z
% 2 swap X and Y
% 3 flip Y
% 4 flip Z

x2=x; y2=y; z2=z;

switch opt
    case 0
        return;
    case 1
        y2=z; z2=y;
    case 2
        x2=y; y2=x;
    case 3
        y2=-y;
    case 4
        z2=-z;
    otherwise
        error("Unknown AXIS_FIX_OPTION");
end
end
