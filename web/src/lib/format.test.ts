import { describe, expect, it } from "vitest";
import { detailText, num, parseCsv, pct, toCsv } from "./format";

describe("num / pct", () => {
  it("formats numbers and refuses non-finite values", () => {
    expect(num(1234567)).toBe("1,234,567");
    expect(num(0.123456)).toBe("0.1235");
    expect(num(Number.NaN)).toBe("n/a");
    expect(num(null)).toBe("n/a");
    expect(pct(0.904)).toBe("90%");
    expect(pct(undefined)).toBe("n/a");
  });
});

describe("detailText", () => {
  it("handles strings, problem lists and unknowns", () => {
    expect(detailText("nope")).toBe("nope");
    expect(detailText([{ message: "a" }, { msg: "b" }])).toBe("a; b");
    expect(detailText(undefined, "fallback")).toBe("fallback");
  });
});

describe("parseCsv", () => {
  it("reads quotes, CRLF and drops empty cells", () => {
    const r = parseCsv('a,b,c\r\n1,"x, y",\r\n2,"say ""hi""",3\r\n');
    expect(r.columns).toEqual(["a", "b", "c"]);
    expect(r.rows).toEqual([{ a: "1", b: "x, y" }, { a: "2", b: 'say "hi"', c: "3" }]);
  });
  it("caps rows but reports the total", () => {
    const r = parseCsv("a\n1\n2\n3\n", 2);
    expect(r.rows).toHaveLength(2);
    expect(r.total).toBe(3);
  });
});

describe("toCsv", () => {
  it("quotes cells and defuses formulas", () => {
    const out = toCsv([{ a: "=1+1", b: "x,y" }]);
    expect(out).toBe("a,b\n'=1+1,\"x,y\"");
  });
});
