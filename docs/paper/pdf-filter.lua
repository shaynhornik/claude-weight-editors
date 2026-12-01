-- Pandoc Lua filter for the PDF build (does not change paper.md).
-- 1. Pipe tables: set column widths from content length so wide tables wrap inside the page.
-- 2. Plain code blocks: use a breaking Verbatim environment so long lines do not overflow.
local function plain(el) return pandoc.utils.stringify(el) end

local function measure(tbl)
  local ncol = #tbl.colspecs
  local maxlen, longest = {}, {}
  for i = 1, ncol do maxlen[i] = 1; longest[i] = 1 end
  local function scan(rows)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        if i <= ncol then
          local s = plain(cell.contents)
          if #s > maxlen[i] then maxlen[i] = #s end
          for w in s:gmatch("%S+") do
            if #w > longest[i] then longest[i] = #w end
          end
        end
      end
    end
  end
  scan(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do scan(body.body) end
  return ncol, maxlen, longest
end

function Table(tbl)
  local ncol, maxlen, longest = measure(tbl)
  local w, total = {}, 0
  for i = 1, ncol do
    w[i] = math.max(longest[i] + 2, math.min(maxlen[i], 34) + 2)
    if maxlen[i] <= 24 then w[i] = math.max(w[i], maxlen[i] * 1.8 + 4) end  -- short columns: never wrap
    total = total + w[i]
  end
  w[1] = w[1] * 1.45 ; total = total + w[1] * (1 - 1/1.45)  -- first column holds row labels: never wrap
  for i = 1, ncol do
    local align = tbl.colspecs[i][1]
    tbl.colspecs[i] = { align, w[i] / total }
  end
  return tbl
end

function CodeBlock(cb)
  if #cb.classes == 0 then
    return pandoc.RawBlock("latex",
      "\\begin{Verbatim}[breaklines,breakanywhere,fontsize=\\footnotesize,frame=single,framesep=3pt,rulecolor=\\color{gray}]\n"
      .. cb.text .. "\n\\end{Verbatim}")
  end
end
