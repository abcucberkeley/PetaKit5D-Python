function [names, bytes, saveLog, loadLog] = pkpy_matfile_ref(specText, pyDir)
% MATLAB's side of the MAT-file cases (tests/io/test_matfile.py) in an oracle session.
% specText: the cases as JSON (test_matfile.oracle_spec()); pyDir: the files write_mat made
% (py<version>/<case>_<i>.mat).
% names, bytes: every file MATLAB saves (ml7.3/, ml7/, ml6/ <case>.mat; ascii/<case>.txt),
%   by its path and its bytes (uint8 column), for read_mat to read;
% saveLog: one line per save that failed or warned;
% loadLog: per file write_mat made, '<py<version>/<case>_<i>> ok' when load gives the case's
%   value (class, size, complexity, sparsity, fields and their order, every bit), else why not.

spec = jsondecode(specText);
cases = spec.cases;
if ~iscell(cases)
    cases = num2cell(cases);
end
out = fullfile(pwd, 'ml_saved');
vers = {'7.3', '7', '6'};
for v = 1 : numel(vers)
    mkdir(fullfile(out, ['ml', vers{v}]));
end
mkdir(fullfile(out, 'ascii'));
saveLog = {};
names = {};
for c = 1 : numel(cases)
    cs = cases{c};
    S = struct();
    S.(cs.name) = eval(cs.matlab);
    for v = 1 : numel(vers)
        rel = ['ml', vers{v}, '/', cs.name, '.mat'];
        lastwarn('');
        try
            save(fullfile(out, rel), '-struct', 'S', ['-v', vers{v}]);
            names{end + 1, 1} = rel; %#ok<AGROW>
        catch ME
            saveLog{end + 1, 1} = sprintf('%s error %s', rel, ME.identifier); %#ok<AGROW>
        end
        [wmsg, wid] = lastwarn;
        if ~isempty(wmsg)
            saveLog{end + 1, 1} = sprintf('%s warning %s', rel, wid); %#ok<AGROW>
        end
    end
end
asc = spec.ascii;
if ~iscell(asc)
    asc = num2cell(asc);
end
for c = 1 : numel(asc)
    a = asc{c};
    x = eval(a.matlab); %#ok<NASGU>
    opts = a.opts;
    if ischar(opts)
        opts = {opts};
    elseif isempty(opts)
        opts = {};
    end
    rel = ['ascii/', a.name, '.txt'];
    lastwarn('');
    save(fullfile(out, rel), 'x', '-ascii', opts{:});
    names{end + 1, 1} = rel; %#ok<AGROW>
    [wmsg, wid] = lastwarn;
    if ~isempty(wmsg)
        saveLog{end + 1, 1} = sprintf('%s warning %s', rel, wid); %#ok<AGROW>
    end
end
bytes = cell(numel(names), 1);
for k = 1 : numel(names)
    fid = fopen(fullfile(out, names{k}), 'r');
    bytes{k} = fread(fid, Inf, '*uint8');
    fclose(fid);
end
if isempty(saveLog)
    saveLog = cell(0, 1);
end

loadLog = {};
for c = 1 : numel(cases)
    cs = cases{c};
    if ~cs.write
        continue;
    end
    want = eval(cs.matlab);
    cvers = cs.versions;
    if ischar(cvers)
        cvers = {cvers};
    end
    for v = 1 : numel(cvers)
        d = dir(fullfile(pyDir, ['py', cvers{v}], [cs.name, '_*.mat']));
        d = d(~cellfun(@isempty, regexp({d.name}, ['^', cs.name, '_\d+\.mat$'], 'once')));
        if isempty(d)
            loadLog{end + 1, 1} = sprintf('py%s/%s_0 no file', cvers{v}, cs.name); %#ok<AGROW>
        end
        for k = 1 : numel(d)
            key = sprintf('py%s/%s', cvers{v}, d(k).name(1 : end - 4));
            lastwarn('');
            try
                L = load(fullfile(d(k).folder, d(k).name));
                wmsg = lastwarn;
                f = fieldnames(L);
                if ~isequal(f, {cs.name})
                    msg = sprintf('variables {%s}', strjoin(f', ','));
                else
                    msg = pkpy_matfile_same(L.(cs.name), want, cs.name);
                end
                if isempty(msg) && ~isempty(wmsg)
                    msg = ['warning: ', wmsg];
                end
            catch ME
                msg = ['error: ', ME.identifier, ' ', ME.message];
            end
            if isempty(msg)
                msg = 'ok';
            end
            loadLog{end + 1, 1} = sprintf('%s %s', key, strrep(msg, newline, ' ')); %#ok<AGROW>
        end
    end
end
if isempty(loadLog)
    loadLog = cell(0, 1);
end
end
