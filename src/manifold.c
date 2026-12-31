// SPDX-FileCopyrightText: 2026 Erin Catto
// SPDX-License-Identifier: MIT

// Dirk Gregorius contributed portions of this code

#include "manifold.h"

#include "algorithm.h"
#include "shape.h"

#include "box3d/math_functions.h"

// This was extended to make the wedge shape get the correct incident face.
// Instead of looking directly for the most anti-parallel face, we first find the closest vertex (passed in).
// Then we look for all edges coming out of that vertex and look for the edge that is
// most perpendicular to the reference normal.
// Then from that edge, we select the adjacent face that is most anti-parallel to the reference normal.
int b3FindIncidentFace( const b3HullData* hull, b3Vec3 refNormal, int vertexIndex )
{
	B3_ASSERT( 0 <= vertexIndex && vertexIndex < hull->vertexCount );

	const b3HullVertex* vertices = b3GetHullVertices( hull );
	const b3HullHalfEdge* edges = b3GetHullEdges( hull );
	const b3Plane* planes = b3GetHullPlanes( hull );
	const b3Vec3* points = b3GetHullPoints( hull );

	int minEdgeIndex = -1;
	float minEdgeProjection = FLT_MAX;

	const b3HullVertex* vertex = vertices + vertexIndex;
	B3_ASSERT( vertex );

	int edgeIndex = vertex->edge;
	const b3HullHalfEdge* edge = edges + edgeIndex;
	b3Vec3 edgeOrigin = points[edge->origin];
	B3_ASSERT( edge->origin == vertexIndex );

	do
	{
		const b3HullHalfEdge* twin = edges + edge->twin;
		b3Vec3 twinOrigin = points[twin->origin];

		b3Vec3 axis = b3Normalize( b3Sub( twinOrigin, edgeOrigin ) );
		float edgeProjection = b3AbsFloat( b3Dot( axis, refNormal ) );
		if ( edgeProjection < minEdgeProjection )
		{
			minEdgeIndex = edgeIndex;
			minEdgeProjection = edgeProjection;
		}

		edgeIndex = twin->next;
		edge = edges + edgeIndex;
		B3_ASSERT( edge->origin == vertexIndex );
	}
	while ( edge != edges + vertex->edge );
	B3_ASSERT( minEdgeIndex >= 0 );

	const b3HullHalfEdge* minEdge = edges + minEdgeIndex;
	int minFaceIndex1 = minEdge->face;
	b3Plane minPlane1 = planes[minFaceIndex1];

	const b3HullHalfEdge* minTwin = edges + minEdge->twin;
	int minFaceIndex2 = minTwin->face;
	b3Plane minPlane2 = planes[minFaceIndex2];

	return b3Dot( minPlane1.normal, refNormal ) < b3Dot( minPlane2.normal, refNormal ) ? minFaceIndex1 : minFaceIndex2;
}

bool b3IsHullSupportPoint( const b3HullData* hull, b3Vec3 direction, b3Vec3 point )
{
	b3Vec3 support = b3GetHullPoints( hull )[b3FindHullSupportVertex( hull, direction )];
	return b3Dot( direction, b3Sub( support, point ) ) <= B3_LINEAR_SLOP;
}

bool b3HasShallowEdge( const b3HullData* hull, int faceIndex )
{
	const b3HullHalfEdge* edges = b3GetHullEdges( hull );
	const float* cosines = b3GetHullEdgeCosines( hull );

	int startIndex = b3GetHullFaces( hull )[faceIndex].edge;
	int edgeIndex = startIndex;
	do
	{
		if ( cosines[edgeIndex >> 1] > B3_SHALLOW_EDGE_COSINE )
		{
			return true;
		}

		edgeIndex = edges[edgeIndex].next;
	}
	while ( edgeIndex != startIndex );

	return false;
}

int b3FindShallowFace( const b3HullData* hull, int faceIndex, b3Vec3 point, b3Vec3 direction )
{
	const b3HullFace* faces = b3GetHullFaces( hull );
	const b3HullHalfEdge* edges = b3GetHullEdges( hull );
	const b3Plane* planes = b3GetHullPlanes( hull );
	const b3Vec3* points = b3GetHullPoints( hull );

	int currentFace = faceIndex;
	int previousFace = B3_NULL_INDEX;
	for ( int i = 0; i < hull->faceCount; ++i )
	{
		b3Plane plane = planes[currentFace];
		float distance = b3PlaneSeparation( plane, point ) / b3Dot( plane.normal, direction );
		b3Vec3 target = b3MulSub( point, distance, direction );

		int nextFace = B3_NULL_INDEX;
		int startIndex = faces[currentFace].edge;
		int edgeIndex = startIndex;
		do
		{
			const b3HullHalfEdge* edge = edges + edgeIndex;
			const b3HullHalfEdge* twin = edges + edge->twin;
			b3Vec3 origin = points[edge->origin];
			if ( b3ScalarTripleProduct( b3Sub( points[twin->origin], origin ), plane.normal, b3Sub( target, origin ) ) > 0.0f )
			{
				nextFace = twin->face;
				break;
			}

			edgeIndex = edge->next;
		}
		while ( edgeIndex != startIndex );

		if ( nextFace == B3_NULL_INDEX || nextFace == previousFace )
		{
			return currentFace;
		}

		if ( b3Dot( planes[nextFace].normal, planes[faceIndex].normal ) <= B3_SHALLOW_EDGE_COSINE )
		{
			return B3_NULL_INDEX;
		}

		previousFace = currentFace;
		currentFace = nextFace;
	}

	return B3_NULL_INDEX;
}

static bool b3IsFaceNearPlane( const b3HullData* hull, int faceIndex, b3Plane plane, float distance )
{
	const b3HullHalfEdge* edges = b3GetHullEdges( hull );
	const b3Vec3* points = b3GetHullPoints( hull );
	int startIndex = b3GetHullFaces( hull )[faceIndex].edge;
	int edgeIndex = startIndex;
	do
	{
		if ( b3PlaneSeparation( plane, points[edges[edgeIndex].origin] ) < -distance )
		{
			return false;
		}

		edgeIndex = edges[edgeIndex].next;
	}
	while ( edgeIndex != startIndex );

	return true;
}

int b3FindCenterFaces( int faceIndices[B3_MAX_CENTER_FACES], const b3HullData* hull, int faceIndex, b3Vec3 center,
					   b3Vec3 direction )
{
	int centerFace = b3FindShallowFace( hull, faceIndex, center, direction );
	if ( centerFace == B3_NULL_INDEX )
	{
		faceIndices[0] = faceIndex;
		return 1;
	}

	const b3HullHalfEdge* edges = b3GetHullEdges( hull );
	const float* cosines = b3GetHullEdgeCosines( hull );
	const b3Vec3* points = b3GetHullPoints( hull );
	b3Plane plane = b3GetHullPlanes( hull )[centerFace];
	float distance = b3PlaneSeparation( plane, center ) / b3Dot( plane.normal, direction );
	b3Vec3 target = b3MulSub( center, distance, direction );
	float radius = 0.05f * B3_LINEAR_SLOP;

	faceIndices[0] = centerFace;
	int count = 1;
	for ( int i = 0; i < count; ++i )
	{
		int startIndex = b3GetHullFaces( hull )[faceIndices[i]].edge;
		int edgeIndex = startIndex;
		do
		{
			const b3HullHalfEdge* edge = edges + edgeIndex;
			const b3HullHalfEdge* twin = edges + edge->twin;
			bool isNear = false;
			if ( cosines[edgeIndex >> 1] > B3_SHALLOW_EDGE_COSINE && count < B3_MAX_CENTER_FACES )
			{
				b3Vec3 nearest = b3PointToSegmentDistance( points[edge->origin], points[twin->origin], target );
				isNear = b3DistanceSquared( target, nearest ) < radius * radius;
			}

			for ( int j = 0; j < count && isNear; ++j )
			{
				isNear = faceIndices[j] != twin->face;
			}

			if ( isNear && b3IsFaceNearPlane( hull, twin->face, plane, B3_SHALLOW_REUSE_DISTANCE ) )
			{
				faceIndices[count] = twin->face;
				count += 1;
			}

			edgeIndex = edge->next;
		}
		while ( edgeIndex != startIndex );
	}

	return count;
}

static bool b3IsStandingOnFace( const b3HullData* hull, int faceIndex, b3Vec3 direction )
{
	const b3HullHalfEdge* edges = b3GetHullEdges( hull );
	const b3Vec3* points = b3GetHullPoints( hull );
	float support = b3Dot( direction, points[b3FindHullSupportVertex( hull, direction )] );
	float lower = -FLT_MAX;
	float upper = FLT_MAX;

	int startIndex = b3GetHullFaces( hull )[faceIndex].edge;
	int edgeIndex = startIndex;
	do
	{
		float depth = b3Dot( direction, points[edges[edgeIndex].origin] );
		lower = b3MaxFloat( lower, depth );
		upper = b3MinFloat( upper, depth );
		edgeIndex = edges[edgeIndex].next;
	}
	while ( edgeIndex != startIndex );

	return lower >= support && upper >= support - B3_SPECULATIVE_DISTANCE;
}

int b3FindSupportFaces( int faceIndices[B3_MAX_CENTER_FACES + 1], const b3HullData* hull, int touchingFace, b3Vec3 center,
						b3Vec3 direction )
{
	int count = b3FindCenterFaces( faceIndices, hull, touchingFace, center, direction );
	for ( int i = 0; i < count; ++i )
	{
		if ( faceIndices[i] == touchingFace )
		{
			return count;
		}
	}

	if ( b3IsStandingOnFace( hull, faceIndices[0], direction ) )
	{
		return count;
	}

	faceIndices[count] = touchingFace;
	return count + 1;
}

static bool b3IsCorner( const b3LocalManifoldPoint* point )
{
	return point->pair.owner1 == point->pair.owner2;
}

static float b3GetQuadArea( const b3Vec3 quad[4], b3Vec3 normal )
{
	float area1 = b3ScalarTripleProduct( normal, b3Sub( quad[1], quad[0] ), b3Sub( quad[3], quad[2] ) );
	float area2 = b3ScalarTripleProduct( normal, b3Sub( quad[2], quad[0] ), b3Sub( quad[3], quad[1] ) );
	float area3 = b3ScalarTripleProduct( normal, b3Sub( quad[3], quad[0] ), b3Sub( quad[2], quad[1] ) );
	return b3MaxFloat( b3AbsFloat( area1 ), b3MaxFloat( b3AbsFloat( area2 ), b3AbsFloat( area3 ) ) );
}

int b3KeepDeepestCorners( b3LocalManifoldPoint points[4], int count, b3Vec3 normal, const b3LocalManifoldPoint* candidates,
						  int candidateCount )
{
	float linearSlop = B3_LINEAR_SLOP;
	float minSeparation = FLT_MAX;
	for ( int i = 0; i < count; ++i )
	{
		minSeparation = b3MinFloat( minSeparation, points[i].separation - 0.1f * linearSlop );
	}

	const b3LocalManifoldPoint* deepest = NULL;
	for ( int i = 0; i < candidateCount; ++i )
	{
		if ( candidates[i].separation < minSeparation && b3IsCorner( candidates + i ) )
		{
			deepest = candidates + i;
			minSeparation = deepest->separation;
		}
	}

	if ( count < 4 )
	{
		if ( deepest != NULL )
		{
			points[count] = *deepest;
			count += 1;
		}

		return count;
	}

	if ( deepest != NULL )
	{
		float bestArea = -1.0f;
		int bestIndex = 0;
		for ( int i = 0; i < 4; ++i )
		{
			b3Vec3 quad[4] = { points[0].point, points[1].point, points[2].point, points[3].point };
			quad[i] = deepest->point;
			float area = b3GetQuadArea( quad, normal );
			if ( area > bestArea )
			{
				bestArea = area;
				bestIndex = i;
			}
		}

		points[bestIndex] = *deepest;
	}

	int highestIndex = 0;
	for ( int i = 1; i < 4; ++i )
	{
		highestIndex = points[i].separation > points[highestIndex].separation ? i : highestIndex;
	}

	b3LocalManifoldPoint highest = points[highestIndex];
	if ( highest.separation > 5.0f * B3_SPECULATIVE_DISTANCE )
	{
		for ( int i = 0; i < candidateCount; ++i )
		{
			bool isLower = candidates[i].separation < highest.separation && b3IsCorner( candidates + i );
			for ( int j = 0; j < 4 && isLower; ++j )
			{
				isLower = b3DistanceSquared( candidates[i].point, points[j].point ) > linearSlop * linearSlop;
			}

			highest = isLower ? candidates[i] : highest;
		}

		points[highestIndex] = highest;
	}

	return count;
}

b3FeaturePair b3MakeFeaturePair( b3FeatureOwner owner1, int index1, b3FeatureOwner owner2, int index2 )
{
	B3_ASSERT( 0 <= index1 && index1 <= UINT8_MAX );
	B3_ASSERT( 0 <= index2 && index2 <= UINT8_MAX );

	b3FeaturePair pair;
	pair.index1 = (uint8_t)index1;
	pair.owner1 = (uint8_t)owner1;
	pair.index2 = (uint8_t)index2;
	pair.owner2 = (uint8_t)owner2;
	return pair;
}

// This logic seems wrong but it is designed so that choosing
// face A or B as the reference face does not change the resulting
// feature pair. This way the contact impulses are persisted even
// if there is reference face flip-flop. This is verified in the
// HullAndHull sample using the b3SATCache with a manual feature
// specified such as b3_manualFaceAxisA.
b3FeaturePair b3FlipPair( b3FeaturePair pair )
{
	B3_ASSERT( pair.owner1 == 0 || pair.owner1 == 1 );
	B3_ASSERT( pair.owner2 == 0 || pair.owner2 == 1 );
	B3_SWAP( pair.owner1, pair.owner2 );
	pair.owner1 = 1 - pair.owner1;
	pair.owner2 = 1 - pair.owner2;
	B3_SWAP( pair.index1, pair.index2 );
	return pair;
}

#if B3_ENABLE_VALIDATION
bool b3ValidatePolygon( b3ClipVertex* polygon, int count )
{
	// Empty polygons are valid (we can clip away all points when re-constructing manifolds from cache)
	if ( count == 0 )
	{
		return true;
	}

	// Validate that incoming and outgoing edges match
	b3ClipVertex vertex1 = polygon[count - 1];
	for ( int i = 0; i < count; ++i )
	{
		b3ClipVertex vertex2 = polygon[i];

		if ( vertex1.pair.owner2 != vertex2.pair.owner1 )
		{
			return false;
		}

		if ( vertex1.pair.index2 != vertex2.pair.index1 )
		{
			return false;
		}

		vertex1 = vertex2;
	}

	return true;
}
#endif

int b3ClipPolygon( b3ClipVertex* out, b3ClipVertex* polygon, int count, b3Plane clipPlane, int edge, b3Plane refPlane )
{
	B3_ASSERT( count >= 3 );

	b3ClipVertex vertex1 = polygon[count - 1];
	float distance1 = b3PlaneSeparation( clipPlane, vertex1.position );
	int outCount = 0;

	for ( int index = 0; index < count; ++index )
	{
		b3ClipVertex vertex2 = polygon[index];
		float distance2 = b3PlaneSeparation( clipPlane, vertex2.position );

		// Clip edge against plane (Sutherland-Hodgman clipping)
		if ( distance1 <= 0.0f && distance2 <= 0.0f )
		{
			// Both vertices are behind the plane - keep vertex2
			out[outCount] = vertex2;
			outCount += 1;
		}
		else if ( distance1 <= 0.0f && distance2 > 0.0f )
		{
			// Vertex1 is behind of the plane, vertex2 is in front -> intersection point
			float fraction = distance1 / ( distance1 - distance2 );
			b3Vec3 position = b3MulAdd( vertex1.position, fraction, b3Sub( vertex2.position, vertex1.position ) );

			// Keep intersection point and adjust outgoing edge
			b3ClipVertex vertex;
			vertex.position = position;
			vertex.separation = b3PlaneSeparation( refPlane, position );
			vertex.pair = vertex2.pair;
			vertex.pair.owner2 = b3_featureShapeA;
			vertex.pair.index2 = (uint8_t)edge;
			out[outCount] = vertex;
			outCount += 1;
		}
		else if ( distance2 <= 0.0f && distance1 > 0.0f )
		{
			// Vertex1 is in front, vertex2 is behind of the plane, -> intersection point
			float fraction = distance1 / ( distance1 - distance2 );
			b3Vec3 position = b3MulAdd( vertex1.position, fraction, b3Sub( vertex2.position, vertex1.position ) );

			// Keep intersection point and adjust incoming edge
			b3ClipVertex vertex;
			vertex.position = position;
			vertex.separation = b3PlaneSeparation( refPlane, position );
			vertex.pair = vertex1.pair;
			vertex.pair.owner1 = b3_featureShapeA;
			vertex.pair.index1 = (uint8_t)edge;
			out[outCount] = vertex;
			outCount += 1;

			// And also keep vertex2
			out[outCount] = vertex2;
			outCount += 1;
		}

		// Keep vertex2 as starting vertex for next edge
		vertex1 = vertex2;
		distance1 = distance2;
	}

	B3_VALIDATE( b3ValidatePolygon( out, outCount ) );

	return outCount;
}
