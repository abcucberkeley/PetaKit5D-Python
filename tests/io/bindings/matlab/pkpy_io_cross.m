function [results, names, data, same] = pkpy_io_cross(folder)
% MATLAB's side of the binding matrix as one oracle case: io1_cross_mex on the prepared folder
% (cross_driver.py prepare), then the files the mex wrote that the Python checks read (mex/,
% mex1/, wt/). results: results_mex.json's text; names: the files' '/' paths relative to the
% folder; data: each file's bytes (uint8 row), or empty where same names a file of the same
% path with the same bytes: the Python file under py/ or pydirect/ (kept once, in the input), or
% for mex1/ and wt/ the mex's file under mex/ (listed before them).

io1_cross_mex(folder);
results = fileread(fullfile(folder, 'results_mex.json'));
names = {};
data = {};
same = {};
subs = {'mex', 'mex1', 'wt'};
for s = 1 : numel(subs)
    rels = listFiles(folder, subs{s});
    rels = sort(rels);
    for k = 1 : numel(rels)
        b = readBytes(fullfile(folder, rels{k}));
        rest = rels{k}(numel(subs{s}) + 2 : end);
        alias = '';
        cands = {'py', 'pydirect'};
        if ~strcmp(subs{s}, 'mex')
            cands{end + 1} = 'mex'; %#ok<AGROW>
        end
        for cand = cands
            p = fullfile(folder, cand{1}, rest);
            if isfile(p) && isequal(readBytes(p), b)
                alias = [cand{1}, '/', rest];
                break;
            end
        end
        names{end + 1} = rels{k}; %#ok<AGROW>
        same{end + 1} = alias; %#ok<AGROW>
        if isempty(alias)
            data{end + 1} = b; %#ok<AGROW>
        else
            data{end + 1} = zeros(1, 0, 'uint8'); %#ok<AGROW>
        end
    end
end
end


function rels = listFiles(folder, rel)
% the files under folder/rel, as '/' paths relative to folder
rels = {};
d = dir(fullfile(folder, rel));
for k = 1 : numel(d)
    if any(strcmp(d(k).name, {'.', '..'}))
        continue;
    end
    r = [rel, '/', d(k).name];
    if d(k).isdir
        rels = [rels, listFiles(folder, r)]; %#ok<AGROW>
    else
        rels{end + 1} = r; %#ok<AGROW>
    end
end
end


function b = readBytes(fn)
fid = fopen(fn, 'r');
b = fread(fid, Inf, '*uint8')';
fclose(fid);
end
