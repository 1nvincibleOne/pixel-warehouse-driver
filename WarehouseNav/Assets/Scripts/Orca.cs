using System.Collections.Generic;
using UnityEngine;

// ORCA (Optimal Reciprocal Collision Avoidance, van den Berg et al. 2011).
// Port of the RVO2 velocity-space linear program for disc agents (no static obstacles:
// shelves are handled by the grid planner, robots by ORCA).
public struct OrcaNeighbor
{
    public Vector2 pos;
    public Vector2 vel;
    public float radius;
    public float responsibility; // 0.5 = reciprocal partner, 1.0 = do all the avoiding
}

public static class Orca
{
    struct Line { public Vector2 point; public Vector2 direction; }
    const float Eps = 1e-5f;

    static float Det(Vector2 a, Vector2 b) => a.x * b.y - a.y * b.x;

    public static Vector2 ComputeVelocity(Vector2 pos, Vector2 vel, float radius, Vector2 prefVel,
        float maxSpeed, List<OrcaNeighbor> neighbors, float timeHorizon, float dt)
    {
        var lines = new List<Line>(neighbors.Count);
        float invTimeHorizon = 1f / timeHorizon;
        foreach (var n in neighbors)
        {
            Vector2 relPos = n.pos - pos;
            Vector2 relVel = vel - n.vel;
            float distSq = relPos.sqrMagnitude;
            float combinedRadius = radius + n.radius;
            float combinedRadiusSq = combinedRadius * combinedRadius;
            Line line;
            Vector2 u;
            if (distSq > combinedRadiusSq)
            {
                Vector2 w = relVel - invTimeHorizon * relPos;
                float wLengthSq = w.sqrMagnitude;
                float dot1 = Vector2.Dot(w, relPos);
                if (dot1 < 0f && dot1 * dot1 > combinedRadiusSq * wLengthSq)
                {
                    float wLength = Mathf.Sqrt(wLengthSq);
                    Vector2 unitW = w / wLength;
                    line.direction = new Vector2(unitW.y, -unitW.x);
                    u = (combinedRadius * invTimeHorizon - wLength) * unitW;
                }
                else
                {
                    float leg = Mathf.Sqrt(distSq - combinedRadiusSq);
                    if (Det(relPos, w) > 0f)
                        line.direction = new Vector2(relPos.x * leg - relPos.y * combinedRadius,
                                                     relPos.x * combinedRadius + relPos.y * leg) / distSq;
                    else
                        line.direction = -new Vector2(relPos.x * leg + relPos.y * combinedRadius,
                                                      -relPos.x * combinedRadius + relPos.y * leg) / distSq;
                    float dot2 = Vector2.Dot(relVel, line.direction);
                    u = dot2 * line.direction - relVel;
                }
            }
            else
            {
                float invTimeStep = 1f / dt;
                Vector2 w = relVel - invTimeStep * relPos;
                float wLength = w.magnitude;
                Vector2 unitW = wLength > Eps ? w / wLength : Vector2.up;
                line.direction = new Vector2(unitW.y, -unitW.x);
                u = (combinedRadius * invTimeStep - wLength) * unitW;
            }
            line.point = vel + n.responsibility * u;
            lines.Add(line);
        }

        Vector2 result = Vector2.zero;
        int lineFail = LinearProgram2(lines, maxSpeed, prefVel, false, ref result);
        if (lineFail < lines.Count)
            LinearProgram3(lines, lineFail, maxSpeed, ref result);
        return result;
    }

    static bool LinearProgram1(List<Line> lines, int lineNo, float radius, Vector2 optVelocity, bool directionOpt, ref Vector2 result)
    {
        float dotProduct = Vector2.Dot(lines[lineNo].point, lines[lineNo].direction);
        float discriminant = dotProduct * dotProduct + radius * radius - lines[lineNo].point.sqrMagnitude;
        if (discriminant < 0f) return false;
        float sqrtDisc = Mathf.Sqrt(discriminant);
        float tLeft = -dotProduct - sqrtDisc;
        float tRight = -dotProduct + sqrtDisc;
        for (int i = 0; i < lineNo; ++i)
        {
            float denominator = Det(lines[lineNo].direction, lines[i].direction);
            float numerator = Det(lines[i].direction, lines[lineNo].point - lines[i].point);
            if (Mathf.Abs(denominator) <= Eps)
            {
                if (numerator < 0f) return false;
                continue;
            }
            float t = numerator / denominator;
            if (denominator >= 0f) tRight = Mathf.Min(tRight, t);
            else tLeft = Mathf.Max(tLeft, t);
            if (tLeft > tRight) return false;
        }
        if (directionOpt)
        {
            result = Vector2.Dot(optVelocity, lines[lineNo].direction) > 0f
                ? lines[lineNo].point + tRight * lines[lineNo].direction
                : lines[lineNo].point + tLeft * lines[lineNo].direction;
        }
        else
        {
            float t = Vector2.Dot(lines[lineNo].direction, optVelocity - lines[lineNo].point);
            if (t < tLeft) result = lines[lineNo].point + tLeft * lines[lineNo].direction;
            else if (t > tRight) result = lines[lineNo].point + tRight * lines[lineNo].direction;
            else result = lines[lineNo].point + t * lines[lineNo].direction;
        }
        return true;
    }

    static int LinearProgram2(List<Line> lines, float radius, Vector2 optVelocity, bool directionOpt, ref Vector2 result)
    {
        if (directionOpt) result = optVelocity * radius;
        else if (optVelocity.sqrMagnitude > radius * radius) result = optVelocity.normalized * radius;
        else result = optVelocity;
        for (int i = 0; i < lines.Count; ++i)
        {
            if (Det(lines[i].direction, lines[i].point - result) > 0f)
            {
                Vector2 tempResult = result;
                if (!LinearProgram1(lines, i, radius, optVelocity, directionOpt, ref result))
                {
                    result = tempResult;
                    return i;
                }
            }
        }
        return lines.Count;
    }

    static void LinearProgram3(List<Line> lines, int beginLine, float radius, ref Vector2 result)
    {
        float distance = 0f;
        for (int i = beginLine; i < lines.Count; ++i)
        {
            if (Det(lines[i].direction, lines[i].point - result) > distance)
            {
                var projLines = new List<Line>();
                for (int j = 0; j < i; ++j)
                {
                    Line line;
                    float determinant = Det(lines[i].direction, lines[j].direction);
                    if (Mathf.Abs(determinant) <= Eps)
                    {
                        if (Vector2.Dot(lines[i].direction, lines[j].direction) > 0f) continue;
                        line.point = 0.5f * (lines[i].point + lines[j].point);
                    }
                    else
                    {
                        line.point = lines[i].point + (Det(lines[j].direction, lines[i].point - lines[j].point) / determinant) * lines[i].direction;
                    }
                    line.direction = (lines[j].direction - lines[i].direction).normalized;
                    projLines.Add(line);
                }
                Vector2 tempResult = result;
                if (LinearProgram2(projLines, radius, new Vector2(-lines[i].direction.y, lines[i].direction.x), true, ref result) < projLines.Count)
                    result = tempResult;
                distance = Det(lines[i].direction, lines[i].point - result);
            }
        }
    }
}
