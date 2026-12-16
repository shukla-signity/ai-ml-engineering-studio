import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Badge, Button, Empty, Notice, Table, Td } from "./ui";

describe("ui", () => {
  it("shows API text as plain text, never as HTML", () => {
    const hostile = '<img src=x onerror="alert(1)"><b>bold</b>';
    const { container } = render(<Notice>{hostile}</Notice>);
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("b")).toBeNull();
    expect(screen.getByRole("alert")).toHaveTextContent(hostile);
  });

  it("disables a busy button so it cannot be pressed twice", () => {
    render(<Button busy>Save</Button>);
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
  });

  it("renders tables, badges and empty states", () => {
    render(<><Badge tone="ok">live</Badge><Empty title="Nothing yet">Add one</Empty><Table head={["A"]}><tr><Td>cell</Td></tr></Table></>);
    expect(screen.getByText("live")).toBeInTheDocument();
    expect(screen.getByText("Nothing yet")).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "A" })).toBeInTheDocument();
  });
});
